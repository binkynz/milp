//! Deterministic multi-objective OR benchmark generator and exact verifier for
//! `milp-bench run --suite multilevel`.
//!
//! Generates 22 feasible multi-level instances (across 6 canonical OR families: 4 variants each of
//! `block_assign_part`, `fac_cap_minmax`, `sparse_bundle_setpack`, and `multi_knap_fixed`, plus
//! 3 variants each of `cond_card_cover` and `wide_sparse_assign`, spanning 417–9,020 variables
//! and 2–8 lexicographic levels) using `SplitMix64`, supports deterministic row/column
//! permutation, solves via `milp-mip` (`LexOrchestrator`), and independently verifies every primal
//! solution and level dual bound in exact arithmetic.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::model::{
    annotation, builder, column, indicator, level, objective, priority, problem, row, tie,
};
use milp_core::{check, clock, domain, exec as core_exec};
use milp_exact::{integer, number};
use milp_mip::config::types as config_types;
use milp_mip::solve::holds;
use milp_mip::{config, metrics, solve};

use crate::runner;

const SUITE_SEED: u64 = 0x9b6e_34a7_52d1_8f03;

/// One deterministically generated multi-objective benchmark instance.
#[non_exhaustive]
#[derive(Clone)]
pub struct MultilevelInstance {
    /// Canonical instance identifier.
    pub name: String,
    /// OR structural family name (`block_assign_part`, `fac_cap_minmax`,
    /// `sparse_bundle_setpack`, `multi_knap_fixed`, `cond_card_cover`, or `wide_sparse_assign`).
    pub family: &'static str,
    /// Canonical multi-level MIP formulation.
    pub problem: problem::MipProblem,
    /// Caller-level options (per-level overrides and combinations).
    pub options: solve::SolveOptions,
}

/// Request parameters for executing one [`MultilevelInstance`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct MultilevelRunRequest {
    /// Deterministic work-unit budget per instance.
    pub work_limit: u64,
    /// Number of parallel solver worker threads (`>= 1`).
    pub threads: u16,
    /// Base `milp-mip` engine configuration.
    pub engine_config: config::EngineConfig,
    /// Optional per-instance wall-clock safety net.
    pub timeout: Option<Duration>,
    /// Optional deterministic row/column permutation index.
    pub permutation: Option<u32>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);

        z ^ (z >> 31)
    }

    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        if lo >= hi {
            return lo;
        }
        let span = u128::try_from(i128::from(hi) - i128::from(lo) + 1).unwrap_or(1);
        let rem = u128::from(self.next_u64()) % span;
        let delta = i128::try_from(rem).unwrap_or(0);

        i64::try_from(i128::from(lo) + delta).unwrap_or(lo)
    }

    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        if lo >= hi {
            return lo;
        }
        let span = u64::try_from(hi - lo + 1).unwrap_or(1);
        let rem = self.next_u64() % span;

        lo + usize::try_from(rem).unwrap_or(0)
    }

    fn coin(&mut self, num: u64, den: u64) -> bool {
        den > 0 && (self.next_u64() % den) < num
    }

    fn shuffle(&mut self, values: &mut [usize]) {
        for i in (1..values.len()).rev() {
            let bound = u64::try_from(i.saturating_add(1)).unwrap_or(u64::MAX);
            let j = usize::try_from(self.next_u64() % bound).unwrap_or(0);
            values.swap(i, j);
        }
    }
}

fn hash_name(name: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for b in name.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Generates the canonical 22-instance deterministic multi-objective benchmark suite across all 6
/// general OR families (`block_assign_part`, `fac_cap_minmax`, `sparse_bundle_setpack`,
/// `multi_knap_fixed`, `cond_card_cover`, `wide_sparse_assign`).
#[must_use]
pub fn generate_suite() -> Vec<MultilevelInstance> {
    let mut rng = SplitMix64::new(SUITE_SEED);
    let mut suite = Vec::with_capacity(22);

    for variant in 0..4 {
        suite.push(gen_block_assign_part(&mut rng, variant));
    }
    for variant in 0..4 {
        suite.push(gen_fac_cap_minmax(&mut rng, variant));
    }
    for variant in 0..4 {
        suite.push(gen_sparse_bundle_setpack(&mut rng, variant));
    }
    for variant in 0..4 {
        suite.push(gen_multi_knap_fixed(&mut rng, variant));
    }
    for variant in 0..3 {
        suite.push(gen_cond_card_cover(&mut rng, variant));
    }
    for variant in 0..3 {
        suite.push(gen_wide_sparse_assign(&mut rng, variant));
    }

    suite
}

/// Returns a copy of `inst` with columns and constraint rows deterministically permuted according
/// to `perm_idx` (`perm_idx == 0` returns an unchanged clone).
#[must_use]
pub fn permute_instance(inst: &MultilevelInstance, perm_idx: u32) -> MultilevelInstance {
    if perm_idx == 0 {
        return inst.clone();
    }

    let seed = hash_name(&inst.name)
        .wrapping_add(u64::from(perm_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ 0xbf58_476d_1ce4_e5b9;
    let mut rng = SplitMix64::new(seed);
    let prob = &inst.problem;
    let ncols = prob.columns().len();
    let nrows = prob.rows().len();

    let mut new_to_old_col: Vec<usize> = (0..ncols).collect();
    rng.shuffle(&mut new_to_old_col);
    let mut old_to_new_col: Vec<usize> = vec![0; ncols];
    for (new_slot, &old_slot) in new_to_old_col.iter().enumerate() {
        if let Some(dst) = old_to_new_col.get_mut(old_slot) {
            *dst = new_slot;
        }
    }

    let mut new_to_old_row: Vec<usize> = (0..nrows).collect();
    rng.shuffle(&mut new_to_old_row);
    let mut old_to_new_row: Vec<usize> = vec![0; nrows];
    for (new_slot, &old_slot) in new_to_old_row.iter().enumerate() {
        if let Some(dst) = old_to_new_row.get_mut(old_slot) {
            *dst = new_slot;
        }
    }

    let map_col = |cid: column::Id| -> column::Id {
        let mapped = old_to_new_col
            .get(cid.slot())
            .copied()
            .unwrap_or(cid.slot());
        column::Id::new(u32::try_from(mapped).unwrap_or(u32::MAX))
    };
    let map_row = |rid: row::Id| -> row::Id {
        let mapped = old_to_new_row
            .get(rid.slot())
            .copied()
            .unwrap_or(rid.slot());
        row::Id::new(u32::try_from(mapped).unwrap_or(u32::MAX))
    };

    let cols: Vec<column::Column> = new_to_old_col
        .iter()
        .filter_map(|&old_slot| {
            prob.columns()
                .get(column::Id::new(u32::try_from(old_slot).unwrap_or(u32::MAX)))
                .copied()
        })
        .collect();

    let rows: Vec<row::Row> = new_to_old_row
        .iter()
        .filter_map(|&old_slot| {
            let old_row = prob
                .rows()
                .get(row::Id::new(u32::try_from(old_slot).unwrap_or(u32::MAX)))?;
            let remapped = remap_terms(old_row.terms(), &map_col);
            Some(row::Row::from_domain(
                remapped,
                old_row.domain_range(),
                old_row.origin(),
            ))
        })
        .collect();

    let inds: Vec<indicator::Indicator> = prob
        .indicators()
        .records()
        .iter()
        .map(|ind| {
            indicator::Indicator::new(
                map_col(ind.literal()),
                map_col(ind.forced()),
                map_row(ind.row()),
            )
        })
        .collect();

    let objs: Vec<objective::Objective> = prob
        .objectives()
        .objectives()
        .iter()
        .map(|obj| objective::Objective::new(remap_terms(obj.terms(), &map_col)))
        .collect();

    let lvls: Vec<level::Level> = prob
        .objectives()
        .levels()
        .map(|(_, lvl)| {
            level::Level::new(
                lvl.objective(),
                lvl.offset(),
                lvl.grid(),
                lvl.rule(),
                lvl.row().map(&map_row),
                lvl.position(),
            )
        })
        .collect();

    let ties: Vec<tie::Entry> = prob
        .tie()
        .entries()
        .iter()
        .map(|e| tie::Entry::new(e.coordinate(), map_col(e.column()), e.scale()))
        .collect();

    let old_classes = prob.priorities().classes();
    let new_classes = if old_classes.len() == ncols {
        new_to_old_col
            .iter()
            .map(|&old_slot| old_classes.get(old_slot).copied().flatten())
            .collect()
    } else {
        Vec::new()
    };
    let priorities = priority::Order::new(new_classes, prob.priorities().indicators());

    let ann_entries: Vec<annotation::Entry> = prob
        .annotations()
        .entries()
        .iter()
        .map(|entry| {
            let vals = match entry.target() {
                annotation::Target::Columns => new_to_old_col
                    .iter()
                    .map(|&old_slot| entry.values().get(old_slot).copied().flatten())
                    .collect(),
                annotation::Target::Rows => new_to_old_row
                    .iter()
                    .map(|&old_slot| entry.values().get(old_slot).copied().flatten())
                    .collect(),
            };
            annotation::Entry::new(entry.key(), entry.target(), vals)
        })
        .collect();

    let permuted_prob = problem::MipProblem::new(
        column::Columns::new(cols),
        row::Rows::new(rows),
        indicator::Indicators::new(inds),
        objective::Objectives::new(objs, lvls),
        tie::Order::new(ties),
        priorities,
        annotation::Annotations::new(ann_entries),
    );

    MultilevelInstance {
        name: inst.name.clone(),
        family: inst.family,
        problem: permuted_prob,
        options: inst.options.clone(),
    }
}

fn remap_terms(
    terms: &[(column::Id, i64)],
    map_col: &dyn Fn(column::Id) -> column::Id,
) -> Vec<(column::Id, i64)> {
    row::Sum::new(
        terms
            .iter()
            .map(|&(cid, coeff)| (map_col(cid), i128::from(coeff))),
    )
    .map_or_else(Vec::new, row::Sum::into_terms)
}

/// Solves and independently checks one [`MultilevelInstance`].
pub fn run_instance(inst: &MultilevelInstance, req: &MultilevelRunRequest) -> crate::BenchRow {
    let started = Instant::now();
    let effective_inst = match req.permutation {
        Some(p) if p > 0 => permute_instance(inst, p),
        _ => inst.clone(),
    };

    let rows = effective_inst.problem.rows().len();
    let cols = effective_inst.problem.columns().len();
    let total_levels = effective_inst.problem.objectives().levels().count();
    let published = format!("levels:{total_levels}");

    let mut cfg = req.engine_config;
    cfg.control.work.work_limit = Some(req.work_limit);
    let (cfg_exec, core_exec) = if req.threads <= 1 {
        (
            config_types::ExecutionMode::Inline,
            core_exec::Execution::Inline,
        )
    } else {
        let Ok(cfg_wc) = config_types::WorkerCount::new(req.threads) else {
            return error_row(
                &effective_inst,
                (rows, cols),
                ("error", "error"),
                &published,
                started,
                format!("invalid thread count {}", req.threads),
            );
        };
        let Ok(core_wc) = core_exec::WorkerCount::new(req.threads) else {
            return error_row(
                &effective_inst,
                (rows, cols),
                ("error", "error"),
                &published,
                started,
                format!("invalid thread count {}", req.threads),
            );
        };
        (
            config_types::ExecutionMode::Dedicated(cfg_wc),
            core_exec::Execution::Dedicated(core_wc),
        )
    };
    cfg.runtime.execution = cfg_exec;

    let cancel = clock::CancelToken::new();
    let solve_opts = effective_inst
        .options
        .clone()
        .with_execution(core_exec)
        .with_cancel(cancel.clone());

    let prob_arc = Arc::new(effective_inst.problem);
    let timed = runner::run_with_timeout(req.timeout, &cancel, || {
        solve::LexOrchestrator::new().solve(Arc::clone(&prob_arc), &cfg, &solve_opts)
    });
    let timed_out = timed.outcome == runner::TimeoutOutcome::TimedOut;
    let lex_out = match timed.value {
        Ok(out) => out,
        Err(err) => {
            return error_row_from_prob(
                &inst.name,
                inst.family,
                (rows, cols),
                ("error", "wrong"),
                &published,
                started,
                err.to_string(),
            );
        }
    };

    let status = match lex_out.verdict() {
        solve::LevelVerdict::Optimal => "optimal",
        solve::LevelVerdict::Infeasible => "infeasible",
        solve::LevelVerdict::Unbounded => "unbounded",
        solve::LevelVerdict::InfeasibleOrUnbounded => "infeasible-or-unbounded",
        solve::LevelVerdict::Feasible => "feasible",
        solve::LevelVerdict::Unknown
            if timed_out || lex_out.stop_reason() == solve::StopReason::Cancelled =>
        {
            "timeout"
        }
        _ => "unknown",
    };

    let level0_obj = lex_out
        .levels
        .level_values
        .first()
        .map(number::Rational::to_big_rational);
    let level0_bnd = match status {
        "infeasible" | "unbounded" => None,
        _ => lex_out
            .levels
            .dual_bounds
            .first()
            .and_then(Option::as_ref)
            .map(number::Rational::to_big_rational),
    };

    let levels_done = lex_out
        .levels
        .records
        .iter()
        .filter(|r| {
            matches!(
                r.status.verdict,
                solve::LevelVerdict::Optimal
                    | solve::LevelVerdict::Infeasible
                    | solve::LevelVerdict::Unbounded
            )
        })
        .count();

    let check_err = verify_multilevel_outcome(&prob_arc, status, &lex_out, total_levels);
    let has_incumbent = lex_out.incumbent().is_some();

    let (check_str, verdict, detail) = if let Some(err) = check_err {
        (format!("rejected: {err}"), "wrong".to_owned(), err)
    } else if status == "timeout" {
        (
            if has_incumbent { "met" } else { "none" }.to_owned(),
            "timeout".to_owned(),
            "wall-clock timeout".to_owned(),
        )
    } else {
        let chk = if has_incumbent { "met" } else { "none" };
        let verd = if matches!(status, "optimal" | "infeasible" | "unbounded") {
            "pass"
        } else {
            "open"
        };
        (
            chk.to_owned(),
            verd.to_owned(),
            format!("levels={levels_done}/{total_levels}"),
        )
    };

    let rel_gap = compute_multilevel_rel_gap(status, &lex_out, levels_done, total_levels);
    let root_heur_pct = phase_share_pct(&lex_out.metrics, metrics::Phase::RootHeuristics);
    let root_lp_pct = phase_share_pct(&lex_out.metrics, metrics::Phase::RootLp);

    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "multilevel".to_owned(),
            instance: inst.name.clone(),
            group: inst.family.to_owned(),
            rows,
            cols,
        },
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict,
            objective: fmt_big_rat(level0_obj.as_ref()),
            bound: fmt_big_rat(level0_bnd.as_ref()),
            published,
            check: check_str,
            detail,
        },
        stats: crate::BenchStats {
            work: lex_out.metrics.total_raw(),
            nodes: lex_out.metrics.nodes_processed(),
            pivots: 0,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime {
            levels_done,
            has_incumbent,
            root_heur_pct: Some(root_heur_pct),
            root_lp_pct: Some(root_lp_pct),
            rel_gap,
        },
    }
}

fn verify_multilevel_outcome(
    prob: &problem::MipProblem,
    status: &str,
    lex_out: &solve::SolveOutcome,
    total_levels: usize,
) -> Option<String> {
    if status == "infeasible" {
        return Some("planted-feasible multilevel instance returned infeasible verdict".to_owned());
    }
    if status == "optimal" && lex_out.incumbent().is_none() {
        return Some("optimal verdict claimed without primal incumbent".to_owned());
    }
    if let Some(inc) = lex_out.incumbent() {
        match check::check_problem(prob, &inc.candidate.values, check::CheckMode::Integral) {
            Ok(checked_vals) => {
                if checked_vals != lex_out.levels.level_values {
                    return Some(format!(
                        "claimed level values {:?} != checked {:?}",
                        lex_out.levels.level_values, checked_vals
                    ));
                }
            }
            Err(err) => return Some(format!("check_problem rejected incumbent: {err}")),
        }
    }

    for (idx, rec) in lex_out.levels.records.iter().enumerate() {
        if let (Some(obj), Some(bnd)) = (&rec.bounds.objective_value, &rec.bounds.dual_bound)
            && bnd > obj
        {
            return Some(format!(
                "level {idx} dual bound {bnd} exceeds objective {obj}"
            ));
        }
        if rec.status.verdict == solve::LevelVerdict::Optimal
            && let (Some(obj), Some(bnd)) = (&rec.bounds.objective_value, &rec.bounds.dual_bound)
            && bnd != obj
        {
            return Some(format!(
                "optimal level {idx} dual bound {bnd} != objective {obj}"
            ));
        }
    }

    if status == "optimal" {
        if lex_out.levels.level_values.len() != total_levels {
            return Some(format!(
                "optimal status returned {} level values for {total_levels} levels",
                lex_out.levels.level_values.len()
            ));
        }
        for idx in 0..total_levels {
            let val = lex_out.levels.level_values.get(idx);
            let bnd = lex_out.levels.dual_bounds.get(idx).and_then(Option::as_ref);
            if val != bnd {
                return Some(format!(
                    "optimal level {idx} value {val:?} != dual bound {bnd:?}"
                ));
            }
        }
    }

    None
}

fn compute_multilevel_rel_gap(
    status: &str,
    lex_out: &solve::SolveOutcome,
    levels_done: usize,
    total_levels: usize,
) -> Option<f64> {
    if status == "optimal" {
        return Some(0.0);
    }
    if matches!(
        status,
        "infeasible" | "unbounded" | "infeasible-or-unbounded"
    ) {
        return None;
    }
    if levels_done < total_levels && lex_out.levels.records.len() == levels_done {
        return None;
    }
    let last_rec = lex_out.levels.records.last()?;
    let obj = last_rec.bounds.objective_value.as_ref()?.to_big_rational();
    let bnd = last_rec.bounds.dual_bound.as_ref()?.to_big_rational();
    let diff = (&obj - &bnd).abs();
    let one = BigRational::from_integer(BigInt::from(1));
    let scale = obj.abs().max(one);
    (diff / scale).to_f64().filter(|g| g.is_finite())
}

fn phase_share_pct(m: &metrics::SearchMetrics, phase: metrics::Phase) -> f64 {
    let total = m.total_raw();
    if total == 0 {
        return 0.0;
    }

    (100.0 * (m.phase_raw(phase) as f64) / (total as f64)).clamp(0.0, 100.0)
}

fn fmt_big_rat(v: Option<&BigRational>) -> String {
    match v {
        None => "-".to_owned(),
        Some(r) if r.is_integer() => r.numer().to_string(),
        Some(r) => {
            let s = r.to_string();
            if s.len() <= 32 {
                s
            } else {
                r.to_f64().map_or(s, |f| format!("{f:.12e}"))
            }
        }
    }
}

fn error_row(
    inst: &MultilevelInstance,
    dims: (usize, usize),
    status_verdict: (&str, &str),
    published: &str,
    started: Instant,
    detail: String,
) -> crate::BenchRow {
    error_row_from_prob(
        &inst.name,
        inst.family,
        dims,
        status_verdict,
        published,
        started,
        detail,
    )
}

fn error_row_from_prob(
    name: &str,
    family: &str,
    (rows, cols): (usize, usize),
    (status, verdict): (&str, &str),
    published: &str,
    started: Instant,
    detail: String,
) -> crate::BenchRow {
    crate::BenchRow {
        id: crate::BenchIdentity {
            suite: "multilevel".to_owned(),
            instance: name.to_owned(),
            group: family.to_owned(),
            rows,
            cols,
        },
        outcome: crate::BenchOutcome {
            status: status.to_owned(),
            verdict: verdict.to_owned(),
            objective: "-".to_owned(),
            bound: "-".to_owned(),
            published: published.to_owned(),
            check: "none".to_owned(),
            detail,
        },
        stats: crate::BenchStats {
            work: 0,
            nodes: 0,
            pivots: 0,
            wall_ms: started.elapsed().as_millis(),
        },
        anytime: crate::BenchAnytime::default(),
    }
}

fn derive_grid(
    col_defs: &[column::Column],
    terms: &[(column::Id, i64)],
    offset: i128,
) -> Option<i128> {
    let mut gcd = 0_u128;
    for &(cid, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let kind = col_defs.get(cid.slot())?.integrality();
        if kind != column::Integrality::Integer {
            return None;
        }
        gcd = integer::gcd_u128(gcd, i128::from(coeff).unsigned_abs());
    }
    gcd = integer::gcd_u128(gcd, offset.unsigned_abs());
    let step = if gcd == 0 { 1 } else { gcd };

    i128::try_from(step).ok()
}

struct LevelPushSpec {
    offset: i128,
    rule: level::Rule,
    pos: level::Position,
    attach_hold_row: bool,
    level_slot: u32,
}

fn push_level(
    mb: &mut builder::Builder,
    col_defs: &[column::Column],
    raw_terms: Vec<(column::Id, i64)>,
    spec: LevelPushSpec,
) -> level::Id {
    let terms = row::Sum::new(raw_terms.into_iter().map(|(cid, c)| (cid, i128::from(c))))
        .map_or_else(Vec::new, row::Sum::into_terms);
    let grid = derive_grid(col_defs, &terms, spec.offset);
    let obj_id = mb.objective(terms.clone()).ok();
    let row_id =
        if spec.attach_hold_row && spec.pos == level::Position::Earlier && !terms.is_empty() {
            let mut max_act = 0_i128;
            let mut bounded = true;
            for &(cid, coeff) in &terms {
                let Some(col_def) = col_defs.get(cid.slot()) else {
                    bounded = false;
                    break;
                };
                let side = if coeff > 0 {
                    col_def.upper()
                } else {
                    col_def.lower()
                };
                let Some(b) = side.finite() else {
                    bounded = false;
                    break;
                };
                let Some(prod) = i128::from(coeff).checked_mul(i128::from(b)) else {
                    bounded = false;
                    break;
                };
                let Some(next) = max_act.checked_add(prod) else {
                    bounded = false;
                    break;
                };
                max_act = next;
            }
            if bounded && domain::Bounds::admits(max_act) {
                i64::try_from(max_act).ok().and_then(|upper| {
                    mb.row_domain(
                        terms,
                        domain::Range::AtMost(upper),
                        row::Origin::Level(level::Id::new(spec.level_slot)),
                    )
                    .ok()
                })
            } else {
                None
            }
        } else {
            None
        };

    if let Some(oid) = obj_id {
        mb.level(level::Level::new(
            oid,
            spec.offset,
            grid,
            spec.rule,
            row_id,
            spec.pos,
        ))
        .ok()
        .unwrap_or_else(|| level::Id::new(spec.level_slot))
    } else {
        level::Id::new(spec.level_slot)
    }
}

fn push_bin(mb: &mut builder::Builder, defs: &mut Vec<column::Column>) -> column::Id {
    let col = column::Column::binary().unwrap_or_else(|_| {
        column::Column::new(domain::Bounds::ZERO, column::Integrality::Integer)
    });
    defs.push(col);
    mb.add_column(col).unwrap_or_else(|_| column::Id::new(0))
}

fn push_bounded(
    mb: &mut builder::Builder,
    defs: &mut Vec<column::Column>,
    lo: i64,
    hi: i64,
    kind: column::Integrality,
) -> column::Id {
    let col = column::Column::bounded(lo, hi, kind)
        .unwrap_or_else(|_| column::Column::new(domain::Bounds::ZERO, kind));
    defs.push(col);
    mb.add_column(col).unwrap_or_else(|_| column::Id::new(0))
}

fn add_model_row(
    mb: &mut builder::Builder,
    terms: Vec<(column::Id, i64)>,
    range: domain::Range,
    tag: &mut u32,
) -> Option<row::Id> {
    let canonical = row::Sum::new(terms.into_iter().map(|(c, v)| (c, i128::from(v))))
        .map_or_else(Vec::new, row::Sum::into_terms);
    let rid = mb
        .row_domain(canonical, range, row::Origin::Model(row::Tag::new(*tag)))
        .ok()?;
    *tag = tag.saturating_add(1);

    Some(rid)
}

// Family 1: Block-diagonal generalized assignment + set partitioning (4–8 levels).
fn gen_block_assign_part(rng: &mut SplitMix64, variant: usize) -> MultilevelInstance {
    struct Spec {
        name: &'static str,
        blocks: usize,
        tasks: usize,
        resources: usize,
        levels: usize,
        with_setup: bool,
        coupled: bool,
    }
    let spec = match variant {
        0 => Spec {
            name: "bap_01_disjoint_4l",
            blocks: 14,
            tasks: 8,
            resources: 5,
            levels: 4,
            with_setup: false,
            coupled: false,
        },
        1 => Spec {
            name: "bap_02_setup_6l",
            blocks: 16,
            tasks: 9,
            resources: 6,
            levels: 6,
            with_setup: true,
            coupled: false,
        },
        2 => Spec {
            name: "bap_03_coupled_5l",
            blocks: 24,
            tasks: 10,
            resources: 6,
            levels: 5,
            with_setup: true,
            coupled: true,
        },
        _ => Spec {
            name: "bap_04_balance_8l",
            blocks: 36,
            tasks: 10,
            resources: 7,
            levels: 8,
            with_setup: false,
            coupled: true,
        },
    };

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::new();
    let mut tag = 0_u32;

    let mut block_x: Vec<Vec<Vec<column::Id>>> = Vec::with_capacity(spec.blocks);
    let mut block_y: Vec<Vec<column::Id>> = Vec::with_capacity(spec.blocks);
    let mut planted_assign: Vec<Vec<usize>> = Vec::with_capacity(spec.blocks);
    let mut block_w: Vec<Vec<Vec<i64>>> = Vec::with_capacity(spec.blocks);

    for _b in 0..spec.blocks {
        let mut tasks_cols = Vec::with_capacity(spec.tasks);
        let mut tasks_w = Vec::with_capacity(spec.tasks);
        let mut ref_res = Vec::with_capacity(spec.tasks);
        let mut used_cap = vec![0_i64; spec.resources];
        let mut used_res = vec![false; spec.resources];

        for _i in 0..spec.tasks {
            let mut r_cols = Vec::with_capacity(spec.resources);
            let mut r_w = Vec::with_capacity(spec.resources);
            for _j in 0..spec.resources {
                r_cols.push(push_bin(&mut mb, &mut col_defs));
                r_w.push(rng.range_i64(4, 15));
            }
            let chosen = rng.range_usize(0, spec.resources - 1);
            if let Some(u) = used_cap.get_mut(chosen) {
                *u += r_w.get(chosen).copied().unwrap_or(5);
            }
            if let Some(f) = used_res.get_mut(chosen) {
                *f = true;
            }
            ref_res.push(chosen);
            tasks_cols.push(r_cols);
            tasks_w.push(r_w);
        }

        // Partitioning rows: sum_j x_{b,i,j} = 1.
        for r_cols in &tasks_cols {
            let terms: Vec<(column::Id, i64)> = r_cols.iter().map(|&c| (c, 1)).collect();
            let _ = add_model_row(&mut mb, terms, domain::Range::Equal(1), &mut tag);
        }

        // Block resource capacity rows.
        for j in 0..spec.resources {
            let mut cap_terms = Vec::with_capacity(spec.tasks);
            for i in 0..spec.tasks {
                if let (Some(c), Some(w)) = (
                    tasks_cols.get(i).and_then(|v| v.get(j)).copied(),
                    tasks_w.get(i).and_then(|v| v.get(j)).copied(),
                ) {
                    cap_terms.push((c, w));
                }
            }
            let base = used_cap.get(j).copied().unwrap_or(0);
            let slack = rng.range_i64(0, 3);
            let cap = base.max(4) + slack;
            let _ = add_model_row(&mut mb, cap_terms, domain::Range::AtMost(cap), &mut tag);
        }

        let mut setup_cols = Vec::new();
        if spec.with_setup {
            for j in 0..spec.resources {
                let y = push_bin(&mut mb, &mut col_defs);
                setup_cols.push(y);
                for row_cols in &tasks_cols {
                    if let Some(&x) = row_cols.get(j) {
                        let _ = add_model_row(
                            &mut mb,
                            vec![(x, 1), (y, -1)],
                            domain::Range::AtMost(0),
                            &mut tag,
                        );
                    }
                }
            }
        }

        block_x.push(tasks_cols);
        block_y.push(setup_cols);
        planted_assign.push(ref_res);
        block_w.push(tasks_w);
    }

    if spec.coupled {
        // Weak coupling across adjacent block pairs satisfied by planted assignment.
        for pair in (0..spec.blocks).collect::<Vec<_>>().chunks(2) {
            if let [b0, b1] = pair {
                let mut terms = Vec::new();
                let mut rhs = 0_i64;
                for &b in &[b0, b1] {
                    if let (Some(cols_b), Some(ref_b), Some(w_b)) =
                        (block_x.get(*b), planted_assign.get(*b), block_w.get(*b))
                    {
                        for i in 0..spec.tasks.min(4) {
                            let j = i % spec.resources;
                            if let Some(&c) = cols_b.get(i).and_then(|v| v.get(j)) {
                                let wt = w_b.get(i).and_then(|v| v.get(j)).copied().unwrap_or(3);
                                terms.push((c, wt));
                                if ref_b.get(i).copied() == Some(j) {
                                    rhs += wt;
                                }
                            }
                        }
                    }
                }
                let _ = add_model_row(
                    &mut mb,
                    terms,
                    domain::Range::AtMost(rhs + rng.range_i64(0, 4)),
                    &mut tag,
                );
            }
        }
    }

    // Build L lexicographic objective levels (`Rule::Exact`, alternating attached hold rows).
    for lvl_slot in 0..spec.levels {
        let mut obj_terms = Vec::new();
        for b in 0..spec.blocks {
            let Some(cols_b) = block_x.get(b) else {
                continue;
            };
            for (i, row_cols) in cols_b.iter().enumerate() {
                for (j, &cid) in row_cols.iter().enumerate() {
                    let coeff = match lvl_slot {
                        0 => {
                            // Coarse modular weights creating multi-way ties at Level 0.
                            let raw_w = ((b * 3 + i * 5 + j * 7) % 4) + 1;
                            i64::try_from(raw_w).unwrap_or(1)
                        }
                        1 if spec.with_setup => {
                            if (i + j).is_multiple_of(2) {
                                2
                            } else {
                                5
                            }
                        }
                        _ => rng.range_i64(1, 12),
                    };
                    obj_terms.push((cid, coeff));
                }
            }
            if let Some(y_b) = block_y.get(b) {
                for (j, &yid) in y_b.iter().enumerate() {
                    let w = match lvl_slot {
                        0 => 4,
                        1 => i64::try_from(3 + (j % 4)).unwrap_or(3),
                        _ => rng.range_i64(0, 6),
                    };
                    if w != 0 {
                        obj_terms.push((yid, w));
                    }
                }
            }
        }

        let is_last = lvl_slot + 1 == spec.levels;
        let pos = if is_last {
            level::Position::Last
        } else {
            level::Position::Earlier
        };
        push_level(
            &mut mb,
            &col_defs,
            obj_terms,
            LevelPushSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos,
                attach_hold_row: !is_last && lvl_slot.is_multiple_of(2),
                level_slot: u32::try_from(lvl_slot).unwrap_or(0),
            },
        );
    }

    // Optional canonical tie-breaking coordinates on the first setup/task variables.
    let c0 = tie::Coordinate::new(0);
    if let Some(first_block) = block_x.first() {
        for (pos, cid) in first_block.iter().flatten().take(4).enumerate() {
            let sign = if pos.is_multiple_of(2) { 1 } else { -1 };
            let _ = mb.tie(tie::Entry::new(c0, *cid, sign));
        }
    }

    MultilevelInstance {
        name: spec.name.to_owned(),
        family: "block_assign_part",
        problem: mb.build(),
        options: solve::SolveOptions::new(),
    }
}

// Family 2: Disaggregated facility location + min-max epigraph + cardinality cap (3 levels).
fn gen_fac_cap_minmax(rng: &mut SplitMix64, variant: usize) -> MultilevelInstance {
    struct Spec {
        name: &'static str,
        sites: usize,
        customers: usize,
        degree: usize,
        capacitated: bool,
        cont_flow: bool,
        tol_epigraph: bool,
    }
    let spec = match variant {
        0 => Spec {
            name: "fcm_01_binary_3l",
            sites: 20,
            customers: 110,
            degree: 5,
            capacitated: false,
            cont_flow: false,
            tol_epigraph: false,
        },
        1 => Spec {
            name: "fcm_02_cap_3l",
            sites: 28,
            customers: 180,
            degree: 6,
            capacitated: true,
            cont_flow: true,
            tol_epigraph: false,
        },
        2 => Spec {
            name: "fcm_03_epigraph_3l",
            sites: 36,
            customers: 300,
            degree: 6,
            capacitated: true,
            cont_flow: false,
            tol_epigraph: true,
        },
        _ => Spec {
            name: "fcm_04_large_3l",
            sites: 44,
            customers: 450,
            degree: 7,
            capacitated: true,
            cont_flow: true,
            tol_epigraph: false,
        },
    };

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::new();
    let mut tag = 0_u32;

    let open_vars: Vec<column::Id> = (0..spec.sites)
        .map(|_| push_bin(&mut mb, &mut col_defs))
        .collect();

    // Planted open site set covering all customers within cardinality limit K_max.
    let k_max = (spec.sites * 45 / 100).max(3);
    let mut site_perm: Vec<usize> = (0..spec.sites).collect();
    rng.shuffle(&mut site_perm);
    let open_set: BTreeSet<usize> = site_perm.iter().take(k_max).copied().collect();
    let open_list: Vec<usize> = open_set.iter().copied().collect();

    // Cardinality cap: sum u_j <= K_max.
    let card_terms: Vec<(column::Id, i64)> = open_vars.iter().map(|&u| (u, 1)).collect();
    let _ = add_model_row(
        &mut mb,
        card_terms,
        domain::Range::AtMost(i64::try_from(k_max).unwrap_or(1)),
        &mut tag,
    );

    let flow_kind = if spec.cont_flow {
        column::Integrality::Continuous
    } else {
        column::Integrality::Integer
    };
    let z_kind = if spec.cont_flow || spec.tol_epigraph {
        column::Integrality::Continuous
    } else {
        column::Integrality::Integer
    };
    // Epigraph variable z in [0, 10_000].
    let z_col = push_bounded(&mut mb, &mut col_defs, 0, 10_000, z_kind);

    let mut site_demands = vec![0_i64; spec.sites];
    let mut site_arcs: Vec<Vec<(column::Id, i64)>> = vec![Vec::new(); spec.sites];
    let mut routing_terms: Vec<(column::Id, i64)> = Vec::new();

    for i in 0..spec.customers {
        let demand = rng.range_i64(2, 9);
        let home_site = open_list
            .get(i % open_list.len().max(1))
            .copied()
            .unwrap_or(0);
        if let Some(d_slot) = site_demands.get_mut(home_site) {
            *d_slot += demand;
        }

        let mut nbrs = BTreeSet::new();
        nbrs.insert(home_site);
        while nbrs.len() < spec.degree.min(spec.sites) {
            nbrs.insert(rng.range_usize(0, spec.sites - 1));
        }

        let mut assign_terms = Vec::with_capacity(nbrs.len());
        let mut epi_terms = Vec::with_capacity(nbrs.len() + 1);
        epi_terms.push((z_col, 1));

        for site_idx in nbrs {
            let x = push_bounded(&mut mb, &mut col_defs, 0, 1, flow_kind);
            let cost = rng.range_i64(8, 85);
            assign_terms.push((x, 1));
            epi_terms.push((x, -cost));
            routing_terms.push((x, cost));

            if let Some(u) = open_vars.get(site_idx).copied() {
                // Disaggregated VUB: x_{i,j} - u_j <= 0.
                let _ = add_model_row(
                    &mut mb,
                    vec![(x, 1), (u, -1)],
                    domain::Range::AtMost(0),
                    &mut tag,
                );
            }
            if let Some(arcs) = site_arcs.get_mut(site_idx) {
                arcs.push((x, demand));
            }
        }

        // Assignment equality: sum_{j in N(i)} x_{i,j} = 1.
        let _ = add_model_row(&mut mb, assign_terms, domain::Range::Equal(1), &mut tag);
        // Min-max epigraph: z - sum_{j in N(i)} c_{i,j} x_{i,j} >= 0.
        let _ = add_model_row(&mut mb, epi_terms, domain::Range::AtLeast(0), &mut tag);
    }

    if spec.capacitated {
        for (site_idx, arcs) in site_arcs.into_iter().enumerate() {
            if arcs.is_empty() {
                continue;
            }
            let Some(&u) = open_vars.get(site_idx) else {
                continue;
            };
            let min_cap = site_demands.get(site_idx).copied().unwrap_or(0);
            let total_possible: i64 = arcs.iter().map(|(_, d)| *d).sum();
            let cap = (min_cap + rng.range_i64(2, 16))
                .max(12)
                .min(total_possible.max(12));
            let mut cap_terms = arcs;
            cap_terms.push((u, -cap));
            let _ = add_model_row(&mut mb, cap_terms, domain::Range::AtMost(0), &mut tag);
        }
    }

    // Level 0: fixed opening cost sum f_j u_j.
    let open_cost_terms: Vec<(column::Id, i64)> = open_vars
        .iter()
        .map(|&u| (u, rng.range_i64(20, 90)))
        .collect();
    push_level(
        &mut mb,
        &col_defs,
        open_cost_terms,
        LevelPushSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Earlier,
            attach_hold_row: true,
            level_slot: 0,
        },
    );

    // Level 1: min-max bottleneck epigraph z.
    let lvl1_rule = if spec.tol_epigraph {
        level::Rule::Tolerance {
            numerator: 1,
            denominator: 10,
        }
    } else {
        level::Rule::Exact
    };
    push_level(
        &mut mb,
        &col_defs,
        vec![(z_col, 1)],
        LevelPushSpec {
            offset: 0,
            rule: lvl1_rule,
            pos: level::Position::Earlier,
            attach_hold_row: !spec.tol_epigraph,
            level_slot: 1,
        },
    );

    // Level 2: total linear routing cost sum c_{i,j} x_{i,j}.
    push_level(
        &mut mb,
        &col_defs,
        routing_terms,
        LevelPushSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Last,
            attach_hold_row: false,
            level_slot: 2,
        },
    );

    MultilevelInstance {
        name: spec.name.to_owned(),
        family: "fac_cap_minmax",
        problem: mb.build(),
        options: solve::SolveOptions::new(),
    }
}

// Family 3: Sparse overlapping packing cliques, knapsacks, and covering constraints with
// degenerate zero-cost primary level (2–3 levels).
fn gen_sparse_bundle_setpack(rng: &mut SplitMix64, variant: usize) -> MultilevelInstance {
    struct Spec {
        name: &'static str,
        vars: usize,
        levels: usize,
        zero_pct: u64,
        cliques: usize,
        knapsacks: usize,
        covers: usize,
    }
    let spec = match variant {
        0 => Spec {
            name: "sbs_01_pack_2l",
            vars: 560,
            levels: 2,
            zero_pct: 80,
            cliques: 180,
            knapsacks: 28,
            covers: 65,
        },
        1 => Spec {
            name: "sbs_02_cover_3l",
            vars: 1_100,
            levels: 3,
            zero_pct: 85,
            cliques: 340,
            knapsacks: 48,
            covers: 130,
        },
        2 => Spec {
            name: "sbs_03_bundle_2l",
            vars: 2_000,
            levels: 2,
            zero_pct: 88,
            cliques: 620,
            knapsacks: 72,
            covers: 220,
        },
        _ => Spec {
            name: "sbs_04_dense_3l",
            vars: 3_600,
            levels: 3,
            zero_pct: 90,
            cliques: 1_100,
            knapsacks: 110,
            covers: 380,
        },
    };

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::with_capacity(spec.vars);
    let cols: Vec<column::Id> = (0..spec.vars)
        .map(|_| push_bin(&mut mb, &mut col_defs))
        .collect();

    // Planted feasible reference binary vector (~30% ones).
    let mut ones = Vec::new();
    let mut zeros = Vec::new();
    let mut planted = vec![false; spec.vars];
    for (idx, flag) in planted.iter_mut().enumerate() {
        if rng.coin(3, 10) {
            *flag = true;
            ones.push(idx);
        } else {
            zeros.push(idx);
        }
    }
    if ones.is_empty() {
        if let Some(f) = planted.first_mut() {
            *f = true;
        }
        ones.push(0);
    }

    let mut tag = 0_u32;

    // Sparse overlapping packing cliques: sum_{j in P_r} x_j <= 1 (at most 1 planted-one).
    for r in 0..spec.cliques {
        let sz = rng.range_usize(4, 8);
        let mut chosen = BTreeSet::new();
        if rng.coin(1, 2)
            && let Some(&one_idx) = ones.get((r * 7) % ones.len())
        {
            chosen.insert(one_idx);
        }
        while chosen.len() < sz && !zeros.is_empty() {
            let z_pos = rng.range_usize(0, zeros.len() - 1);
            if let Some(&z_idx) = zeros.get(z_pos) {
                chosen.insert(z_idx);
            }
        }
        if chosen.len() >= 2 {
            let terms: Vec<(column::Id, i64)> = chosen
                .into_iter()
                .filter_map(|idx| cols.get(idx).map(|&cid| (cid, 1)))
                .collect();
            let _ = add_model_row(&mut mb, terms, domain::Range::AtMost(1), &mut tag);
        }
    }

    // Resource knapsacks satisfied by planted reference.
    for _ in 0..spec.knapsacks {
        let sz = rng.range_usize(10, 20);
        let mut used = BTreeSet::new();
        while used.len() < sz {
            used.insert(rng.range_usize(0, spec.vars - 1));
        }
        let mut terms = Vec::with_capacity(used.len());
        let mut rhs = 0_i64;
        for idx in used {
            let w = rng.range_i64(2, 15);
            if let Some(&cid) = cols.get(idx) {
                terms.push((cid, w));
                if planted.get(idx).copied() == Some(true) {
                    rhs += w;
                }
            }
        }
        let slack = rng.range_i64(0, 6);
        let _ = add_model_row(&mut mb, terms, domain::Range::AtMost(rhs + slack), &mut tag);
    }

    // Covering rows satisfied by planted reference.
    for r in 0..spec.covers {
        let sz = rng.range_usize(6, 14);
        let mut chosen = BTreeSet::new();
        // Guarantee at least one planted-one participates so rhs >= 1 is feasible.
        if let Some(&one_idx) = ones.get((r * 11 + 3) % ones.len()) {
            chosen.insert(one_idx);
        }
        while chosen.len() < sz {
            chosen.insert(rng.range_usize(0, spec.vars - 1));
        }
        let mut terms = Vec::with_capacity(chosen.len());
        let mut rhs_max = 0_i64;
        for idx in chosen {
            let a = rng.range_i64(1, 4);
            if let Some(&cid) = cols.get(idx) {
                terms.push((cid, a));
                if planted.get(idx).copied() == Some(true) {
                    rhs_max += a;
                }
            }
        }
        let target = rhs_max.clamp(1, 3);
        let _ = add_model_row(&mut mb, terms, domain::Range::AtLeast(target), &mut tag);
    }

    // Level 0: zero cost on `zero_pct`% of columns, non-zero weights on sparse core.
    let mut lvl0_terms = Vec::new();
    for (idx, &cid) in cols.iter().enumerate() {
        if !rng.coin(spec.zero_pct, 100) || idx < 8 {
            let w = rng.range_i64(-9, 9);
            if w != 0 {
                lvl0_terms.push((cid, w));
            }
        }
    }
    if lvl0_terms.is_empty()
        && let Some(&c0) = cols.first()
    {
        lvl0_terms.push((c0, 1));
    }
    push_level(
        &mut mb,
        &col_defs,
        lvl0_terms,
        LevelPushSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Earlier,
            attach_hold_row: true,
            level_slot: 0,
        },
    );

    // Secondary dense levels.
    for lvl_slot in 1..spec.levels {
        let mut terms = Vec::with_capacity(spec.vars);
        for &cid in &cols {
            let w = rng.range_i64(-15, 15);
            if w != 0 {
                terms.push((cid, w));
            }
        }
        let is_last = lvl_slot + 1 == spec.levels;
        push_level(
            &mut mb,
            &col_defs,
            terms,
            LevelPushSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: if is_last {
                    level::Position::Last
                } else {
                    level::Position::Earlier
                },
                attach_hold_row: !is_last,
                level_slot: u32::try_from(lvl_slot).unwrap_or(1),
            },
        );
    }

    MultilevelInstance {
        name: spec.name.to_owned(),
        family: "sparse_bundle_setpack",
        problem: mb.build(),
        options: solve::SolveOptions::new(),
    }
}

// Family 4: Multi-dimensional knapsack with conditional fixed charges (`builder.indicator` and
// big-M VUB) and exact/tolerance holds via `holds::LevelOptions` / `SolveOptions::level_overrides`.
fn gen_multi_knap_fixed(rng: &mut SplitMix64, variant: usize) -> MultilevelInstance {
    struct Spec {
        name: &'static str,
        items: usize,
        knapsacks: usize,
        levels: usize,
        use_indicators: bool,
        cap_lvl0: Option<u64>,
    }
    let spec = match variant {
        0 => Spec {
            name: "mkf_01_ind_tol_3l",
            items: 200,
            knapsacks: 6,
            levels: 3,
            use_indicators: true,
            cap_lvl0: None,
        },
        1 => Spec {
            name: "mkf_02_vub_abs_4l",
            items: 450,
            knapsacks: 8,
            levels: 4,
            use_indicators: false,
            cap_lvl0: None,
        },
        2 => Spec {
            name: "mkf_03_mix_tol_4l",
            items: 500,
            knapsacks: 10,
            levels: 4,
            use_indicators: true,
            cap_lvl0: Some(150_000),
        },
        _ => Spec {
            name: "mkf_04_cap_5l",
            items: 1_200,
            knapsacks: 12,
            levels: 5,
            use_indicators: false,
            cap_lvl0: None,
        },
    };

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::new();
    let mut tag = 0_u32;

    let mut x_cols = Vec::with_capacity(spec.items);
    let mut y_cols = Vec::with_capacity(spec.items);
    let mut planted_x = Vec::with_capacity(spec.items);
    let mut planted_y = Vec::with_capacity(spec.items);

    for k in 0..spec.items {
        let cap_u = rng.range_i64(8, 24);
        let kind = if k.is_multiple_of(3) {
            column::Integrality::Continuous
        } else {
            column::Integrality::Integer
        };
        let x = push_bounded(&mut mb, &mut col_defs, 0, cap_u, kind);
        let y = push_bin(&mut mb, &mut col_defs);

        let active = rng.coin(45, 100);
        let px = if active { rng.range_i64(1, cap_u) } else { 0 };
        let py = i64::from(active);

        if spec.use_indicators {
            let y_off = push_bin(&mut mb, &mut col_defs);
            // y + y_off == 1.
            let _ = add_model_row(
                &mut mb,
                vec![(y, 1), (y_off, 1)],
                domain::Range::Equal(1),
                &mut tag,
            );
            // Indicator row: x + U * y_off <= U (`y_off == 1 => x <= 0`).
            if let Some(ind_row) = add_model_row(
                &mut mb,
                vec![(x, 1), (y_off, cap_u)],
                domain::Range::AtMost(cap_u),
                &mut tag,
            ) {
                let _ = mb.indicator(y_off, x, ind_row);
            }
        } else {
            // Direct big-M VUB: x - U * y <= 0.
            let _ = add_model_row(
                &mut mb,
                vec![(x, 1), (y, -cap_u)],
                domain::Range::AtMost(0),
                &mut tag,
            );
        }

        x_cols.push(x);
        y_cols.push(y);
        planted_x.push(px);
        planted_y.push(py);
    }

    // D knapsack constraints across (x_k, y_k).
    for _d in 0..spec.knapsacks {
        let mut terms = Vec::with_capacity(spec.items * 2);
        let mut used = 0_i64;
        for k in 0..spec.items {
            if !rng.coin(1, 3) {
                continue;
            }
            let wx = rng.range_i64(1, 6);
            let sy = rng.range_i64(2, 12);
            if let (Some(&xk), Some(&yk)) = (x_cols.get(k), y_cols.get(k)) {
                terms.push((xk, wx));
                terms.push((yk, sy));
                used += wx * planted_x.get(k).copied().unwrap_or(0)
                    + sy * planted_y.get(k).copied().unwrap_or(0);
            }
        }
        if !terms.is_empty() {
            let slack = rng.range_i64(2, 24);
            let _ = add_model_row(
                &mut mb,
                terms,
                domain::Range::AtMost(used + slack),
                &mut tag,
            );
        }
    }

    // Sparse demand floor rows satisfied by planted solution.
    let num_demands = (spec.items / 25).max(4);
    for g in 0..num_demands {
        let mut terms = Vec::new();
        let mut used = 0_i64;
        for k in (g..spec.items).step_by(num_demands) {
            if let Some(&xk) = x_cols.get(k) {
                terms.push((xk, 1));
                used += planted_x.get(k).copied().unwrap_or(0);
            }
        }
        if !terms.is_empty() && used > 0 {
            let target = (used * 3 / 4).max(1);
            let _ = add_model_row(&mut mb, terms, domain::Range::AtLeast(target), &mut tag);
        }
    }

    // Levels 0..L-1 mixing Exact, Tolerance, Absolute, AbsoluteRatio holds.
    let mut solve_opts = solve::SolveOptions::new();
    for lvl_slot in 0..spec.levels {
        let mut terms = Vec::with_capacity(spec.items * 2);
        for k in 0..spec.items {
            let Some(&xk) = x_cols.get(k) else {
                continue;
            };
            let Some(&yk) = y_cols.get(k) else {
                continue;
            };
            match lvl_slot {
                0 => {
                    terms.push((yk, rng.range_i64(5, 25)));
                    if k.is_multiple_of(2) {
                        terms.push((xk, rng.range_i64(-3, 2)));
                    }
                }
                1 => {
                    terms.push((xk, rng.range_i64(-8, 4)));
                    terms.push((yk, rng.range_i64(-2, 6)));
                }
                _ => {
                    if rng.coin(2, 3) {
                        let cx = rng.range_i64(-5, 5);
                        if cx != 0 {
                            terms.push((xk, cx));
                        }
                    }
                    if rng.coin(1, 2) {
                        let cy = rng.range_i64(-6, 6);
                        if cy != 0 {
                            terms.push((yk, cy));
                        }
                    }
                }
            }
        }
        if terms.is_empty()
            && let Some(&y0) = y_cols.first()
        {
            terms.push((y0, 1));
        }

        let is_last = lvl_slot + 1 == spec.levels;
        let rule = if is_last {
            level::Rule::Exact
        } else {
            match (variant + lvl_slot) % 4 {
                0 => level::Rule::Tolerance {
                    numerator: 1,
                    denominator: 20,
                },
                1 => level::Rule::Exact,
                2 => level::Rule::Absolute { amount: 12 },
                _ => level::Rule::AbsoluteRatio {
                    numerator: 7,
                    denominator: 2,
                },
            }
        };

        let lid = push_level(
            &mut mb,
            &col_defs,
            terms,
            LevelPushSpec {
                offset: 0,
                rule,
                pos: if is_last {
                    level::Position::Last
                } else {
                    level::Position::Earlier
                },
                attach_hold_row: !is_last && rule == level::Rule::Exact,
                level_slot: u32::try_from(lvl_slot).unwrap_or(0),
            },
        );

        // Configure explicit `holds::LevelOptions` overrides via `SolveOptions::level_overrides`.
        if lvl_slot == 0
            && let Some(cap) = spec.cap_lvl0
        {
            let ov = holds::LevelOptions::new()
                .with_work_limit(Some(cap))
                .with_unsettled_exact(holds::UnsettledExactPolicy::DropHold);
            solve_opts = solve_opts.with_level_override(lid, ov);
        } else if lvl_slot == 1 {
            let mut ov = holds::LevelOptions::new();
            ov.unsettled_exact = holds::UnsettledExactPolicy::DropHold;
            solve_opts = solve_opts.with_level_override(lid, ov);
        } else if !is_last && lvl_slot == 2 {
            let mut cuts = config::CutConfig::default();
            cuts.schedule.root_rounds =
                config_types::RoundCap::new(4).unwrap_or(cuts.schedule.root_rounds);
            let mut ov = holds::LevelOptions::new();
            ov.resources.cuts = Some(cuts);
            solve_opts = solve_opts.with_level_override(lid, ov);
        }
    }

    MultilevelInstance {
        name: spec.name.to_owned(),
        family: "multi_knap_fixed",
        problem: mb.build(),
        options: solve_opts,
    }
}

// Family 5: Conditional-cardinality set covering with violation indicator (`v == 0 => sum u_g <= 1`),
// cardinality cap (`sum u_g <= K`), VUB linking (`x_{g,p} <= u_g`), and min-max epigraph `T_max`.
fn gen_cond_card_cover(rng: &mut SplitMix64, variant: usize) -> MultilevelInstance {
    struct Spec {
        name: &'static str,
        items: usize,
        groups: usize,
        k_cap: usize,
    }
    let spec = match variant {
        0 => Spec {
            name: "cond_card_cover_30x15",
            items: 30,
            groups: 15,
            k_cap: 2,
        },
        1 => Spec {
            name: "cond_card_cover_60x25",
            items: 60,
            groups: 25,
            k_cap: 2,
        },
        _ => Spec {
            name: "cond_card_cover_100x30",
            items: 100,
            groups: 30,
            k_cap: 3,
        },
    };

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::new();
    let mut tag = 0_u32;

    let mut group_order: Vec<usize> = (0..spec.groups).collect();
    rng.shuffle(&mut group_order);
    let planted_groups: Vec<usize> = group_order.iter().take(spec.k_cap).copied().collect();
    let mut planted_slot = vec![None; spec.groups];
    for (slot, &g) in planted_groups.iter().enumerate() {
        if let Some(dst) = planted_slot.get_mut(g) {
            *dst = Some(slot);
        }
    }

    let miss_lo = (spec.items * 10 / 100).max(2);
    let miss_hi = (spec.items * 15 / 100).max(miss_lo);
    let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(spec.groups);
    let mut item_covers: Vec<Vec<usize>> = vec![Vec::new(); spec.items];

    for (g, slot_opt) in planted_slot.iter().copied().enumerate() {
        let miss_count = rng.range_usize(miss_lo, miss_hi);
        let mut missed = BTreeSet::new();
        let mut candidates: Vec<usize> = match slot_opt {
            Some(slot) => {
                if spec.k_cap == 3 {
                    // Ensure every pair inside the planted triple misses at least one common item
                    // that the remaining triple member covers.
                    for other_slot in 0..spec.k_cap {
                        if other_slot != slot {
                            missed.insert(other_slot);
                        }
                    }
                }
                (0..spec.items)
                    .filter(|&p| p % spec.k_cap != slot && !missed.contains(&p))
                    .collect()
            }
            None => (0..spec.items).collect(),
        };
        rng.shuffle(&mut candidates);
        for p in candidates {
            if missed.len() >= miss_count {
                break;
            }
            missed.insert(p);
        }

        let mut covered = Vec::with_capacity(spec.items.saturating_sub(missed.len()));
        for p in 0..spec.items {
            if !missed.contains(&p) {
                covered.push(p);
                if let Some(list) = item_covers.get_mut(p) {
                    list.push(g);
                }
            }
        }
        group_covers.push(covered);
    }

    let u_cols: Vec<column::Id> = (0..spec.groups)
        .map(|_| push_bin(&mut mb, &mut col_defs))
        .collect();
    let v_col = push_bin(&mut mb, &mut col_defs);
    let v_off_col = push_bin(&mut mb, &mut col_defs);
    let max_excess = i64::try_from(spec.groups.saturating_sub(1)).unwrap_or(1);
    let excess_col = push_bounded(
        &mut mb,
        &mut col_defs,
        0,
        max_excess,
        column::Integrality::Integer,
    );
    let max_t = i64::try_from(spec.items).unwrap_or(1).saturating_mul(24);
    let t_max_col = push_bounded(
        &mut mb,
        &mut col_defs,
        0,
        max_t,
        column::Integrality::Integer,
    );

    // Complement binary `v + v_off == 1` and indicator `v == 0 (v_off == 1) => excess <= 0`.
    let _ = add_model_row(
        &mut mb,
        vec![(v_col, 1), (v_off_col, 1)],
        domain::Range::Equal(1),
        &mut tag,
    );
    let mut excess_terms: Vec<(column::Id, i64)> = u_cols.iter().map(|&u| (u, 1)).collect();
    excess_terms.push((excess_col, -1));
    let _ = add_model_row(&mut mb, excess_terms, domain::Range::AtMost(1), &mut tag);
    if let Some(ind_row) = add_model_row(
        &mut mb,
        vec![(excess_col, 1), (v_off_col, max_excess)],
        domain::Range::AtMost(max_excess),
        &mut tag,
    ) {
        let _ = mb.indicator(v_off_col, excess_col, ind_row);
    }

    // Global cardinality cap: sum_g u_g <= K.
    let cap_terms: Vec<(column::Id, i64)> = u_cols.iter().map(|&u| (u, 1)).collect();
    let _ = add_model_row(
        &mut mb,
        cap_terms,
        domain::Range::AtMost(i64::try_from(spec.k_cap).unwrap_or(2)),
        &mut tag,
    );

    let mut item_arc_terms: Vec<Vec<(column::Id, i64)>> = vec![Vec::new(); spec.items];
    let mut cost_terms: Vec<(column::Id, i64)> = Vec::new();

    for (g, covered_items) in group_covers.iter().enumerate() {
        let Some(&u_g) = u_cols.get(g) else {
            continue;
        };
        let mut epi_terms = Vec::with_capacity(covered_items.len() + 1);
        epi_terms.push((t_max_col, -1));

        for &p in covered_items {
            let x = push_bin(&mut mb, &mut col_defs);
            let cost = rng.range_i64(1, 6);
            let dur = rng.range_i64(4, 24);
            cost_terms.push((x, cost));
            epi_terms.push((x, dur));
            if let Some(row_terms) = item_arc_terms.get_mut(p) {
                row_terms.push((x, 1));
            }
            // VUB linking row: x_{g,p} - u_g <= 0.
            let _ = add_model_row(
                &mut mb,
                vec![(x, 1), (u_g, -1)],
                domain::Range::AtMost(0),
                &mut tag,
            );
        }

        // Epigraph resource usage row: sum_p duration_{g,p} x_{g,p} - T_max <= 0.
        let _ = add_model_row(&mut mb, epi_terms, domain::Range::AtMost(0), &mut tag);
    }

    // Covering equality rows: sum_{g in covers(p)} x_{g,p} == 1.
    for row_terms in item_arc_terms {
        let _ = add_model_row(&mut mb, row_terms, domain::Range::Equal(1), &mut tag);
    }

    // Level 0: Min v.
    push_level(
        &mut mb,
        &col_defs,
        vec![(v_col, 1)],
        LevelPushSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Earlier,
            attach_hold_row: true,
            level_slot: 0,
        },
    );
    // Level 1: Min sum_{g,p} cost_{g,p} x_{g,p}.
    push_level(
        &mut mb,
        &col_defs,
        cost_terms,
        LevelPushSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Earlier,
            attach_hold_row: true,
            level_slot: 1,
        },
    );
    // Level 2: Min T_max.
    push_level(
        &mut mb,
        &col_defs,
        vec![(t_max_col, 1)],
        LevelPushSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Last,
            attach_hold_row: false,
            level_slot: 2,
        },
    );

    let _ = item_covers;
    MultilevelInstance {
        name: spec.name.to_owned(),
        family: "cond_card_cover",
        problem: mb.build(),
        options: solve::SolveOptions::new(),
    }
}

// Family 6: Wide sparse block-partitioned assignment linked to shared group activity indicators
// and resource totals (2 lexicographic levels).
fn gen_wide_sparse_assign(rng: &mut SplitMix64, variant: usize) -> MultilevelInstance {
    struct Spec {
        name: &'static str,
        blocks: usize,
        options: usize,
        groups: usize,
    }
    let spec = match variant {
        0 => Spec {
            name: "wide_sparse_assign_200",
            blocks: 200,
            options: 9,
            groups: 10,
        },
        1 => Spec {
            name: "wide_sparse_assign_500",
            blocks: 500,
            options: 9,
            groups: 10,
        },
        _ => Spec {
            name: "wide_sparse_assign_1000",
            blocks: 1_000,
            options: 9,
            groups: 10,
        },
    };

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::new();
    let mut tag = 0_u32;

    let mut group_order: Vec<usize> = (0..spec.groups).collect();
    rng.shuffle(&mut group_order);
    let active_count = (spec.groups * 7 / 10).max(2);
    let active_groups: Vec<usize> = group_order.iter().take(active_count).copied().collect();

    let mut group_load_terms: Vec<Vec<(column::Id, i64)>> = vec![Vec::new(); spec.groups];
    let mut max_possible_t = vec![0_i64; spec.groups];
    let mut planted_t = vec![0_i64; spec.groups];
    let mut lvl0_terms: Vec<(column::Id, i64)> =
        Vec::with_capacity(spec.blocks * spec.options + spec.groups);
    let mut lvl1_terms: Vec<(column::Id, i64)> =
        Vec::with_capacity(spec.blocks * spec.options + spec.groups);

    for b in 0..spec.blocks {
        let planted_opt = rng.range_usize(0, spec.options.saturating_sub(1));
        let planted_grp = active_groups
            .get(b % active_groups.len().max(1))
            .copied()
            .unwrap_or(0);
        let mut other_groups: Vec<usize> = (0..spec.groups).filter(|&g| g != planted_grp).collect();
        rng.shuffle(&mut other_groups);

        let mut block_row = Vec::with_capacity(spec.options);
        let mut other_cursor = 0_usize;

        for j in 0..spec.options {
            let x = push_bin(&mut mb, &mut col_defs);
            let grp = if j == planted_opt {
                planted_grp
            } else {
                let g = other_groups.get(other_cursor).copied().unwrap_or(0);
                other_cursor = other_cursor.saturating_add(1);
                g
            };
            let w = rng.range_i64(2, 12);
            let c0 = rng.range_i64(1, 5);
            let c1 = rng.range_i64(1, 16);

            block_row.push((x, 1));
            lvl0_terms.push((x, c0));
            lvl1_terms.push((x, c1));
            if let Some(g_terms) = group_load_terms.get_mut(grp) {
                g_terms.push((x, w));
            }
            if let Some(m) = max_possible_t.get_mut(grp) {
                *m = m.saturating_add(w);
            }
            if j == planted_opt
                && let Some(pt) = planted_t.get_mut(grp)
            {
                *pt = pt.saturating_add(w);
            }
        }

        // Partitioning equality: sum_{j} x_{b,j} == 1.
        let _ = add_model_row(&mut mb, block_row, domain::Range::Equal(1), &mut tag);
    }

    let avg_planted = (i64::try_from(spec.blocks).unwrap_or(200) * 7
        / i64::try_from(spec.groups).unwrap_or(10))
    .max(20);

    for (g, mut load_terms) in group_load_terms.into_iter().enumerate() {
        let p_t = planted_t.get(g).copied().unwrap_or(0);
        let m_t = max_possible_t.get(g).copied().unwrap_or(1);
        let cap_g = if p_t > 0 {
            (p_t + rng.range_i64(15, 60)).min(m_t).max(p_t)
        } else {
            avg_planted.min(m_t).max(1)
        };
        let y_g = push_bin(&mut mb, &mut col_defs);
        let t_g = push_bounded(
            &mut mb,
            &mut col_defs,
            0,
            cap_g,
            column::Integrality::Integer,
        );

        // Shared group load total: sum_{(b,j)->g} w_{b,j} x_{b,j} - t_g == 0.
        load_terms.push((t_g, -1));
        let _ = add_model_row(&mut mb, load_terms, domain::Range::Equal(0), &mut tag);

        // Group activity indicator linking: t_g - cap_g * y_g <= 0.
        let _ = add_model_row(
            &mut mb,
            vec![(t_g, 1), (y_g, -cap_g)],
            domain::Range::AtMost(0),
            &mut tag,
        );

        let fixed_cost = rng.range_i64(40, 120);
        let load_cost = rng.range_i64(1, 4);
        lvl0_terms.push((y_g, fixed_cost));
        lvl1_terms.push((t_g, load_cost));
    }

    push_level(
        &mut mb,
        &col_defs,
        lvl0_terms,
        LevelPushSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Earlier,
            attach_hold_row: true,
            level_slot: 0,
        },
    );
    push_level(
        &mut mb,
        &col_defs,
        lvl1_terms,
        LevelPushSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Last,
            attach_hold_row: false,
            level_slot: 1,
        },
    );

    MultilevelInstance {
        name: spec.name.to_owned(),
        family: "wide_sparse_assign",
        problem: mb.build(),
        options: solve::SolveOptions::new(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use milp_core::domain;
    use milp_core::exec as core_exec;
    use milp_core::model::{column, problem, row};
    use milp_mip::{config, solve};

    use crate::multilevel;

    #[test]
    fn generated_suite_covers_all_six_families_within_size_and_level_bounds() {
        let suite = multilevel::generate_suite();
        assert_eq!(suite.len(), 22);

        let families: BTreeSet<&str> = suite.iter().map(|i| i.family).collect();
        assert_eq!(
            families,
            BTreeSet::from([
                "block_assign_part",
                "fac_cap_minmax",
                "sparse_bundle_setpack",
                "multi_knap_fixed",
                "cond_card_cover",
                "wide_sparse_assign",
            ])
        );

        let mut names = BTreeSet::new();
        for inst in &suite {
            assert!(names.insert(inst.name.clone()));
            let ncols = inst.problem.columns().len();
            let nlevels = inst.problem.objectives().levels().count();
            assert!(
                (400..=9_500).contains(&ncols),
                "{} has {ncols} cols outside 400..=9500",
                inst.name
            );
            assert!(
                (2..=8).contains(&nlevels),
                "{} has {nlevels} levels outside 2..=8",
                inst.name
            );
        }

        let ccc: Vec<_> = suite
            .iter()
            .filter(|i| i.family == "cond_card_cover")
            .collect();
        assert_eq!(ccc.len(), 3);
        let ccc_names: BTreeSet<&str> = ccc.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(
            ccc_names,
            BTreeSet::from([
                "cond_card_cover_30x15",
                "cond_card_cover_60x25",
                "cond_card_cover_100x30",
            ])
        );
        for inst in &ccc {
            assert_eq!(inst.problem.objectives().levels().count(), 3);
            assert_eq!(inst.problem.indicators().records().len(), 1);
        }

        let wsa: Vec<_> = suite
            .iter()
            .filter(|i| i.family == "wide_sparse_assign")
            .collect();
        assert_eq!(wsa.len(), 3);
        let wsa_names: BTreeSet<&str> = wsa.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(
            wsa_names,
            BTreeSet::from([
                "wide_sparse_assign_200",
                "wide_sparse_assign_500",
                "wide_sparse_assign_1000",
            ])
        );
        for (inst, (exp_cols, exp_rows)) in wsa.iter().zip([(1820, 221), (4520, 521), (9020, 1021)])
        {
            assert_eq!(inst.problem.columns().len(), exp_cols);
            assert_eq!(inst.problem.rows().len(), exp_rows);
            assert_eq!(inst.problem.objectives().levels().count(), 2);
        }
    }

    #[test]
    fn cond_card_cover_is_infeasible_at_v_zero_and_exact_solvable_at_v_one() {
        let suite = multilevel::generate_suite();
        let ccc_small = suite
            .iter()
            .find(|i| i.name == "cond_card_cover_30x15")
            .expect("cond_card_cover_30x15 present");

        // Fixing `v == 0` forces `sum_g u_g <= 1`, which must be infeasible because every group
        // misses at least 2 items.
        let v_col = ccc_small
            .problem
            .objectives()
            .objectives()
            .first()
            .and_then(|obj| obj.terms().first().map(|&(cid, _)| cid))
            .expect("level 0 objective has violation column v");
        let mut rows: Vec<row::Row> = ccc_small
            .problem
            .rows()
            .iter()
            .map(|(_, r)| r.clone())
            .collect();
        let next_tag = u32::try_from(rows.len()).unwrap_or(u32::MAX);
        rows.push(row::Row::from_domain(
            vec![(v_col, 1)],
            domain::Range::Equal(0),
            row::Origin::Model(row::Tag::new(next_tag)),
        ));
        let cols: Vec<column::Column> = ccc_small
            .problem
            .columns()
            .iter()
            .map(|(_, c)| *c)
            .collect();
        let fixed_prob = Arc::new(problem::MipProblem::new(
            column::Columns::new(cols),
            row::Rows::new(rows),
            ccc_small.problem.indicators().clone(),
            ccc_small.problem.objectives().clone(),
            ccc_small.problem.tie().clone(),
            ccc_small.problem.priorities().clone(),
            ccc_small.problem.annotations().clone(),
        ));
        let cfg = config::EngineConfig::default();
        let opts = solve::SolveOptions::new().with_execution(core_exec::Execution::Inline);
        let out = solve::LexOrchestrator::new()
            .solve(fixed_prob, &cfg, &opts)
            .expect("solve succeeds");
        assert_eq!(out.verdict(), solve::LevelVerdict::Infeasible);

        // Unconstrained smoke solve finds exact-checked `v = 1` and finishes Level 0.
        let req = multilevel::MultilevelRunRequest {
            work_limit: 500_000,
            threads: 1,
            engine_config: cfg,
            timeout: None,
            permutation: None,
        };
        let row = multilevel::run_instance(ccc_small, &req);
        assert_ne!(row.outcome.verdict, "wrong");
        assert!(row.anytime.has_incumbent);
        assert_eq!(row.outcome.objective, "1");
        assert!(row.anytime.levels_done >= 1);

        let wsa_small = suite
            .iter()
            .find(|i| i.name == "wide_sparse_assign_200")
            .expect("wide_sparse_assign_200 present");
        let wsa_row = multilevel::run_instance(wsa_small, &req);
        assert_ne!(wsa_row.outcome.verdict, "wrong");
        assert!(wsa_row.anytime.has_incumbent);
    }

    #[test]
    fn permutation_preserves_problem_dimensions_and_is_deterministic() {
        let suite = multilevel::generate_suite();
        for inst in &suite {
            let p1_a = multilevel::permute_instance(inst, 1);
            let p1_b = multilevel::permute_instance(inst, 1);
            assert_eq!(p1_a.problem, p1_b.problem);
            assert_eq!(p1_a.problem.columns().len(), inst.problem.columns().len());
            assert_eq!(p1_a.problem.rows().len(), inst.problem.rows().len());
            assert_eq!(
                p1_a.problem.indicators().records().len(),
                inst.problem.indicators().records().len()
            );
            assert_eq!(
                p1_a.problem.objectives().levels().count(),
                inst.problem.objectives().levels().count()
            );
        }
    }
}
