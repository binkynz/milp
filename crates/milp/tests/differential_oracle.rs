#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[cfg(feature = "vipr")]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "vipr")]
use std::sync::atomic::{AtomicU64, Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

#[cfg(feature = "vipr")]
use milp::certificate;
use milp::{check, exact, exec, lazy, model, options, solve};

const SUITE_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
#[cfg(feature = "vipr")]
static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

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
        let span = u128::try_from(i128::from(hi) - i128::from(lo) + 1).unwrap_or(1);
        let rem = u128::from(self.next_u64()) % span;
        let delta = i128::try_from(rem).unwrap_or(0);
        i64::try_from(i128::from(lo) + delta).unwrap_or(lo)
    }

    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        let span = u64::try_from(hi - lo + 1).unwrap_or(1);
        let rem = self.next_u64() % span;
        lo + usize::try_from(rem).unwrap_or(0)
    }

    fn coin(&mut self, num: u64, den: u64) -> bool {
        (self.next_u64() % den) < num
    }
}

#[derive(Clone, Debug)]
struct TieCoordSpec {
    direction: model::TieDirection,
    terms: Vec<(model::Var, i64)>,
}

fn rational_to_big(r: &exact::Rational) -> BigRational {
    if let Some((num, den)) = r.as_i128_ratio() {
        return BigRational::new(BigInt::from(num), BigInt::from(den));
    }
    let s = r.to_string();
    if let Some((num_s, den_s)) = s.split_once('/') {
        let num: BigInt = num_s.parse().unwrap();
        let den: BigInt = den_s.parse().unwrap();
        BigRational::new(num, den)
    } else {
        BigRational::from_integer(s.parse::<BigInt>().unwrap())
    }
}

fn evaluate_tie_coords(
    sol: &solve::Solution,
    specs: &[TieCoordSpec],
) -> Vec<(model::TieDirection, BigRational)> {
    specs
        .iter()
        .map(|spec| {
            let mut sum = BigRational::zero();
            for &(var, weight) in &spec.terms {
                let val = rational_to_big(sol.value(var).unwrap());
                sum += BigRational::from_integer(BigInt::from(weight)) * val;
            }
            (spec.direction, sum)
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FacadeSummary {
    status: solve::Status,
    stop_reason: solve::StopReason,
    level_statuses: Vec<solve::Status>,
    level_objectives: Vec<Option<exact::Rational>>,
    level_bounds: Vec<Option<exact::Rational>>,
    hold_kinds: Vec<solve::HoldKind>,
    work_units: u64,
    nodes: u64,
}

fn summarize_outcome(out: &solve::Outcome) -> FacadeSummary {
    let level_statuses = out.levels().iter().map(|l| l.status).collect();
    let level_objectives = out.levels().iter().map(|l| l.objective.clone()).collect();
    let level_bounds = out.levels().iter().map(|l| l.bound.clone()).collect();
    let hold_kinds = out.levels().iter().map(|l| l.hold_kind).collect();
    let stats = out.stats();

    FacadeSummary {
        status: out.status(),
        stop_reason: out.stop_reason(),
        level_statuses,
        level_objectives,
        level_bounds,
        hold_kinds,
        work_units: stats.work.work_units,
        nodes: stats.tree.nodes,
    }
}

fn check_outcome_invariants(label: &str, mode: &str, mdl: &model::Model, out: &solve::Outcome) {
    assert_eq!(
        out.stop_reason(),
        solve::StopReason::Completed,
        "{label} [{mode}] failed to complete: {:?}",
        out.stop_reason()
    );
    match out.status() {
        solve::Status::Optimal => {
            let sol = out
                .solution()
                .unwrap_or_else(|| panic!("{label} [{mode}] Optimal missing solution"));
            let checked =
                check::check_model(mdl, sol, check::CheckMode::Integral).unwrap_or_else(|err| {
                    panic!("{label} [{mode}] solution failed check_model: {err}")
                });
            let reported: Vec<exact::Rational> = out
                .levels()
                .iter()
                .map(|l| l.objective.clone().unwrap())
                .collect();
            assert_eq!(
                checked, reported,
                "{label} [{mode}] checked objectives mismatch reported levels"
            );
            assert_eq!(
                out.objective(),
                checked.first(),
                "{label} [{mode}] top-level objective mismatch"
            );
            for lvl in out.levels() {
                assert_eq!(
                    lvl.status,
                    solve::Status::Optimal,
                    "{label} [{mode}] level {:?} not Optimal",
                    lvl.level
                );
                if lvl.hold_kind == solve::HoldKind::Relative {
                    assert!(
                        lvl.bound.is_some(),
                        "{label} [{mode}] level {:?} missing bound",
                        lvl.level
                    );
                } else {
                    assert_eq!(
                        lvl.bound, lvl.objective,
                        "{label} [{mode}] level {:?} bound != objective",
                        lvl.level
                    );
                }
            }
        }
        solve::Status::Infeasible => {
            assert!(
                out.solution().is_none(),
                "{label} [{mode}] Infeasible must have no solution"
            );
        }
        solve::Status::Unbounded => {
            if let Some(sol) = out.solution() {
                check::check_model(mdl, sol, check::CheckMode::Integral).unwrap_or_else(|err| {
                    panic!("{label} [{mode}] unbounded witness failed check_model: {err}")
                });
            }
            assert!(
                out.ray().is_some(),
                "{label} [{mode}] Unbounded missing ray witness"
            );
        }
        other => panic!("{label} [{mode}] unexpected status: {other:?}"),
    }
}

fn parallel_opts(presolve: options::Presolve, cuts: options::Cuts, seed: u64) -> options::Options {
    options::Options::default()
        .with_presolve(presolve)
        .with_cuts(cuts)
        .with_execution(exec::Execution::Dedicated(
            exec::WorkerCount::new(4).unwrap(),
        ))
        .with_seed(seed)
}

fn minimal_opts(seed: u64) -> options::Options {
    options::Options::default()
        .with_presolve(options::Presolve::Disabled)
        .with_cuts(options::Cuts::Off)
        .with_heuristics(options::Heuristics::Off)
        .with_execution(exec::Execution::Inline)
        .with_seed(seed)
}

#[cfg(feature = "vipr")]
fn temp_vipr_path(stem: &str) -> PathBuf {
    let seq = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "milp-diff-oracle-{}-{seq}-{stem}",
        std::process::id()
    ))
}

struct LazySumCap {
    vars: Vec<model::Var>,
    cap: i64,
    caps: lazy::Capabilities,
    lock_free: bool,
}

impl lazy::LazyFamily for LazySumCap {
    fn capabilities(&self) -> lazy::Capabilities {
        self.caps
    }

    fn support(&self) -> &[model::Var] {
        &self.vars
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        let sum: i128 = self
            .vars
            .iter()
            .filter_map(|&v| point.int_value(v).map(i128::from))
            .sum();
        if sum <= i128::from(self.cap) {
            lazy::LazyVerdict::Accept
        } else {
            let terms = self.vars.iter().map(|&v| (v, 1_i64));
            lazy::LazyVerdict::Reject(vec![lazy::LazyCut::le(terms, self.cap)])
        }
    }

    fn separate(&self, point: &lazy::RelaxedPoint, out: &mut Vec<lazy::LazyCut>) {
        if self.caps != lazy::Capabilities::Fractional {
            return;
        }
        let sum: f64 = self.vars.iter().filter_map(|&v| point.value(v)).sum();
        if sum > (self.cap as f64) + 1e-6 {
            let terms = self.vars.iter().map(|&v| (v, 1_i64));
            out.push(lazy::LazyCut::le(terms, self.cap));
        }
    }

    fn locks(&self, var: model::Var) -> Option<lazy::Locks> {
        if self.lock_free {
            return None;
        }
        if self.vars.contains(&var) {
            Some(lazy::Locks::new(0, 1))
        } else {
            Some(lazy::Locks::NONE)
        }
    }
}

struct LazyChargeFamily {
    triggers: Vec<model::Var>,
    charge: model::Var,
    base_cost: i64,
    unit_cost: i64,
    caps: lazy::Capabilities,
}

impl lazy::LazyFamily for LazyChargeFamily {
    fn capabilities(&self) -> lazy::Capabilities {
        self.caps
    }

    fn support(&self) -> &[model::Var] {
        &self.triggers
    }

    fn owned(&self) -> &[model::Var] {
        std::slice::from_ref(&self.charge)
    }

    fn evaluate_owned(&self, support_vals: &[i64], owned_out: &mut [i64]) -> lazy::LazyEvaluated {
        let Some(slot) = owned_out.first_mut() else {
            return lazy::LazyEvaluated::Unsupported;
        };
        let active: i64 = support_vals
            .iter()
            .copied()
            .fold(0_i64, i64::saturating_add);
        *slot = if active == 0 {
            0
        } else {
            self.base_cost
                .saturating_add(self.unit_cost.saturating_mul(active))
        };
        lazy::LazyEvaluated::Evaluated
    }

    fn complete(&self, point: &lazy::Point) -> Option<lazy::Point> {
        let active: i64 = self
            .triggers
            .iter()
            .filter_map(|&v| point.int_value(v))
            .fold(0_i64, i64::saturating_add);
        let req = if active == 0 {
            0
        } else {
            self.base_cost
                .saturating_add(self.unit_cost.saturating_mul(active))
        };
        point.with_values([(self.charge, req)])
    }

    fn check(&self, point: &lazy::Point) -> lazy::LazyVerdict {
        let active_vars: Vec<model::Var> = self
            .triggers
            .iter()
            .copied()
            .filter(|&v| point.int_value(v).unwrap_or(0) > 0)
            .collect();
        let active_sum: i64 = active_vars
            .iter()
            .filter_map(|&v| point.int_value(v))
            .fold(0_i64, i64::saturating_add);
        let req = if active_sum == 0 {
            0
        } else {
            self.base_cost
                .saturating_add(self.unit_cost.saturating_mul(active_sum))
        };
        let cur = point.int_value(self.charge).unwrap_or(0);
        if cur >= req {
            lazy::LazyVerdict::Accept
        } else {
            let mut terms: Vec<(model::Var, i64)> = active_vars
                .iter()
                .map(|&v| (v, -self.base_cost.saturating_add(self.unit_cost)))
                .collect();
            let k = i64::try_from(active_vars.len()).unwrap_or(0);
            terms.push((self.charge, 1));
            let rhs = -self.base_cost.saturating_mul(k.saturating_sub(1));
            lazy::LazyVerdict::Reject(vec![lazy::LazyCut::ge(terms, rhs)])
        }
    }

    fn separate(&self, point: &lazy::RelaxedPoint, out: &mut Vec<lazy::LazyCut>) {
        if self.caps != lazy::Capabilities::Fractional {
            return;
        }
        let Some(c_val) = point.value(self.charge) else {
            return;
        };
        let active_sum: f64 = self.triggers.iter().filter_map(|&v| point.value(v)).sum();
        if active_sum > 0.05 && c_val + 1e-6 < (self.unit_cost as f64) * active_sum {
            let mut terms: Vec<(model::Var, i64)> = self
                .triggers
                .iter()
                .map(|&v| (v, -self.unit_cost))
                .collect();
            terms.push((self.charge, 1));
            out.push(lazy::LazyCut::ge(terms, 0));
        }
    }

    fn locks(&self, var: model::Var) -> Option<lazy::Locks> {
        if var == self.charge {
            Some(lazy::Locks::new(1, 0))
        } else if self.triggers.contains(&var) {
            Some(lazy::Locks::new(0, 1))
        } else {
            Some(lazy::Locks::NONE)
        }
    }
}

fn build_lex_tie_instance(
    rng: &mut SplitMix64,
    idx: usize,
) -> (model::Model, Vec<TieCoordSpec>, bool) {
    let mut b = model::Builder::new();
    let n = rng.range_usize(5, 7);
    let mut vars = Vec::with_capacity(n);
    let mut is_cont = Vec::with_capacity(n);
    let mut col_lo = Vec::with_capacity(n);
    let mut col_hi = Vec::with_capacity(n);

    for pos in 0..n {
        if pos < 3 {
            vars.push(b.add_binary().unwrap());
            is_cont.push(false);
            col_lo.push(Some(0_i64));
            col_hi.push(Some(1_i64));
        } else if pos == n - 1 && idx.is_multiple_of(3) {
            let v = b.add_continuous(0, 5).unwrap();
            vars.push(v);
            is_cont.push(true);
            col_lo.push(Some(0));
            col_hi.push(Some(5));
        } else if pos == n - 1 && idx % 6 == 2 {
            // Unbounded continuous tail stabilized by linking row below.
            let v = b.add_free_continuous().unwrap();
            vars.push(v);
            is_cont.push(true);
            col_lo.push(None);
            col_hi.push(None);
        } else {
            let hi = rng.range_i64(2, 4);
            vars.push(b.add_integer(0, hi).unwrap());
            is_cont.push(false);
            col_lo.push(Some(0));
            col_hi.push(Some(hi));
        }
    }

    let v0 = *vars.first().unwrap();
    let v1 = *vars.get(1).unwrap();
    let v2 = *vars.get(2).unwrap();
    let v_last = *vars.get(n - 1).unwrap();

    // Stabilize Free variable on idx % 6 == 2 and add rich MIP structure.
    b.add_range(
        vars.get(..n - 1)
            .unwrap()
            .iter()
            .map(|&v| (v, 1_i64))
            .chain([(v_last, -1)]),
        -3,
        6,
    )
    .unwrap();
    b.add_ge([(v0, 2), (v1, 2), (v2, 1), (v_last, 1)], 1)
        .unwrap();
    if idx.is_multiple_of(2) {
        b.add_indicator(
            v0,
            model::ActiveOn::One,
            [(v1, 1), (v2, 2)],
            model::LinearRange::Ge(1),
        )
        .unwrap();
    }

    let num_rows = rng.range_usize(2, 3);
    for r in 0..num_rows {
        let mut terms = Vec::new();
        for (pos, &v) in vars.iter().enumerate() {
            if col_lo.get(pos).copied().flatten().is_none() {
                terms.push((v, if r.is_multiple_of(2) { 1 } else { -1 }));
            } else if rng.coin(3, 5) {
                let c = rng.range_i64(-3, 4);
                if c != 0 {
                    terms.push((v, c));
                }
            }
        }
        if terms.is_empty() {
            terms.push((v0, 2));
            terms.push((v1, 1));
        }
        let mut lo_act = Some(0_i128);
        let mut hi_act = Some(0_i128);
        for &(v, c) in &terms {
            let p = vars.iter().position(|&x| x == v).unwrap();
            let clo = col_lo.get(p).copied().flatten();
            let chi = col_hi.get(p).copied().flatten();
            let (tmin, tmax) = if c >= 0 { (clo, chi) } else { (chi, clo) };
            lo_act = lo_act
                .zip(tmin)
                .map(|(a, b)| a + i128::from(c) * i128::from(b));
            hi_act = hi_act
                .zip(tmax)
                .map(|(a, b)| a + i128::from(c) * i128::from(b));
        }
        if let (Some(lo), Some(hi)) = (lo_act, hi_act) {
            let mid = lo + (hi - lo) / 2;
            match r % 3 {
                0 => b
                    .add_le(terms, i64::try_from(hi.min(mid + 3).max(lo)).unwrap())
                    .unwrap(),
                1 => b
                    .add_ge(terms, i64::try_from(lo.max(mid - 3).min(hi)).unwrap())
                    .unwrap(),
                _ => {
                    let r_lo = lo.max(mid - 2);
                    let r_hi = hi.min(mid + 4).max(r_lo);
                    b.add_range(
                        terms,
                        i64::try_from(r_lo).unwrap(),
                        i64::try_from(r_hi).unwrap(),
                    )
                    .unwrap()
                }
            };
        } else {
            b.add_ge(terms, -12).unwrap();
        }
    }

    // Also stabilize lower/upper on any free var so problem is never unbounded unless intentional.
    if col_lo.get(n - 1).copied().flatten().is_none() {
        b.add_range([(v_last, 1), (v0, -2)], -2, 4).unwrap();
    }

    let n_levels = if idx % 3 == 1 { 3 } else { 2 };
    for l in 0..n_levels {
        let sense = if (idx + l).is_multiple_of(2) {
            model::Sense::Minimize
        } else {
            model::Sense::Maximize
        };
        let mut terms = Vec::new();
        for (pos, &v) in vars.iter().enumerate() {
            if !*is_cont.get(pos).unwrap() || pos == n - 1 {
                let w = rng.range_i64(-3, 3);
                if w != 0 {
                    terms.push((v, w));
                }
            }
        }
        if terms.is_empty() {
            terms.push((v0, 2));
        }
        let offset = rng.range_i64(-4, 6);
        let rule = if l + 1 == n_levels {
            model::HoldRule::Exact
        } else {
            match (idx + l) % 4 {
                0 => model::HoldRule::Exact,
                1 => {
                    let ratio = options::ToleranceRatio::new(
                        u32::try_from(rng.range_i64(1, 3)).unwrap(),
                        6,
                    )
                    .unwrap();
                    model::HoldRule::RelativeTolerance(ratio)
                }
                2 => model::HoldRule::absolute(rng.range_i64(1, 3)).unwrap(),
                _ => model::HoldRule::absolute(exact::Rational::new(3, 2).unwrap()).unwrap(),
            }
        };
        b.add_level(sense, terms, offset, rule).unwrap();
    }

    let mut tie_specs = Vec::new();
    let dir0 = if idx.is_multiple_of(2) {
        model::TieDirection::Minimize
    } else {
        model::TieDirection::Maximize
    };
    let dir1 = if idx.is_multiple_of(2) {
        model::TieDirection::Maximize
    } else {
        model::TieDirection::Minimize
    };
    // Coordinate 0 exercises duplicate cancellation + bit-packed 1 << 40 scale.
    let big = 1_i64 << 40;
    let c0_terms = vec![
        (v0, 3),
        (v0, -3),
        (v1, if idx.is_multiple_of(2) { -big } else { big }),
        (v2, -(1_i64 << 20)),
    ];
    b.add_tie_coordinate(c0_terms.clone(), dir0).unwrap();
    tie_specs.push(TieCoordSpec {
        direction: dir0,
        terms: c0_terms,
    });
    // Coordinate 1: non-superincreasing small integer scales.
    let c1_terms = vec![(v0, 5), (v2, -3)];
    b.add_tie_coordinate(c1_terms.clone(), dir1).unwrap();
    tie_specs.push(TieCoordSpec {
        direction: dir1,
        terms: c1_terms,
    });

    // Only pure-exact holds without continuous tolerance fractionality guarantee unique ties when
    // earlier levels have Tolerance/Absolute; mark whether tie uniqueness is expected.
    let has_tolerant_hold = (0..n_levels - 1).any(|l| !(idx + l).is_multiple_of(4));
    (b.build().unwrap(), tie_specs, !has_tolerant_hold)
}

type LazyChecker = Arc<dyn Fn(&solve::Solution) -> bool + Send + Sync>;

fn build_lazy_instance(rng: &mut SplitMix64, idx: usize) -> (model::Model, LazyChecker) {
    let mut b = model::Builder::new();
    let k = rng.range_usize(4, 5);
    let triggers: Vec<model::Var> = (0..k).map(|_| b.add_binary().unwrap()).collect();
    let use_owned = idx % 2 == 1;
    let caps = if idx.is_multiple_of(2) {
        lazy::Capabilities::IntegralOnly
    } else {
        lazy::Capabilities::Fractional
    };

    let cont = b.add_continuous(0, 3).unwrap();
    b.add_ge(
        triggers.iter().take(3).map(|&v| (v, 1)).chain([(cont, 1)]),
        2,
    )
    .unwrap();

    if use_owned {
        let charge = b.add_integer(0, 200).unwrap();
        let base_cost = rng.range_i64(6, 12);
        let unit_cost = rng.range_i64(2, 5);
        b.add_le(
            triggers.iter().map(|&v| (v, 1_i64)),
            i64::try_from(k).unwrap(),
        )
        .unwrap();

        let fam_terms: Vec<(model::Var, i64)> = triggers
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, 5 + i64::try_from(i).unwrap()))
            .chain([(charge, 1), (cont, 2)])
            .collect();
        b.set_objective(model::Sense::Minimize, fam_terms).unwrap();

        b.add_lazy_family(LazyChargeFamily {
            triggers: triggers.clone(),
            charge,
            base_cost,
            unit_cost,
            caps,
        })
        .unwrap();

        let trig_copy = triggers;
        let checker = Arc::new(move |sol: &solve::Solution| {
            let active: i64 = trig_copy
                .iter()
                .filter_map(|&v| sol.int_value(v))
                .map(|x| i64::try_from(x).unwrap())
                .fold(0_i64, i64::saturating_add);
            let req = if active == 0 {
                0
            } else {
                base_cost.saturating_add(unit_cost.saturating_mul(active))
            };
            let cur = i64::try_from(sol.int_value(charge).unwrap()).unwrap();
            cur >= req
        });
        (b.build().unwrap(), checker)
    } else {
        let cap = if idx == 6 {
            0 // Forces lazy check/cut rejection on triggers when ge requires sum >= 3 -> Infeasible!
        } else {
            i64::try_from(k - 1).unwrap()
        };
        if idx == 6 {
            b.add_ge(triggers.iter().map(|&v| (v, 1)), 3).unwrap();
        } else {
            let t0 = *triggers.first().unwrap();
            let t1 = *triggers.get(1).unwrap();
            b.add_le([(t0, 1), (t1, 1), (cont, -1)], 2).unwrap();
        }
        let sense = if idx.is_multiple_of(4) {
            model::Sense::Maximize
        } else {
            model::Sense::Minimize
        };
        let obj_terms: Vec<(model::Var, i64)> = triggers
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let w = 3 + i64::try_from((i + idx) % 4).unwrap();
                (
                    v,
                    if sense == model::Sense::Maximize {
                        w
                    } else {
                        -w
                    },
                )
            })
            .chain([(
                cont,
                if sense == model::Sense::Maximize {
                    -1
                } else {
                    1
                },
            )])
            .collect();

        if idx == 8 {
            b.add_level(sense, obj_terms, 2, model::HoldRule::absolute(1).unwrap())
                .unwrap();
            b.add_level(
                model::Sense::Minimize,
                [(*triggers.first().unwrap(), 1), (cont, 2)],
                0,
                model::HoldRule::Exact,
            )
            .unwrap();
        } else {
            b.set_objective(sense, obj_terms).unwrap();
        }

        b.add_lazy_family(LazySumCap {
            vars: triggers.clone(),
            cap,
            caps,
            lock_free: idx == 4,
        })
        .unwrap();

        let checker = Arc::new(move |sol: &solve::Solution| {
            let sum: i128 = triggers.iter().filter_map(|&v| sol.int_value(v)).sum();
            sum <= i128::from(cap)
        });
        (b.build().unwrap(), checker)
    }
}

fn build_certified_stress_instance(rng: &mut SplitMix64, idx: usize) -> (model::Model, bool) {
    let mut b = model::Builder::new();
    let x0 = b
        .add_named_var("a", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x1 = b
        .add_named_var("b", model::Bounds::binary(), model::VarKind::Integer)
        .unwrap();
    let x2 = b.add_integer(0, 4).unwrap();
    let c0 = b
        .add_named_var(
            "cont",
            model::Bounds::between(0, 5).unwrap(),
            model::VarKind::Continuous,
        )
        .unwrap();

    b.add_ge([(x0, 2), (x1, 2), (c0, 2)], 3).unwrap();
    b.add_le([(x2, 3), (x0, 2), (x1, 1)], 9).unwrap();

    if idx == 7 || idx == 8 {
        // Odd-sum over even integer coefficients: LP relaxation is fractional (e.g. a=b=c=0.5),
        // requiring multi-node branching VIPR proof under certified mode.
        let mut bi = model::Builder::new();
        let a = bi
            .add_named_var("a", model::Bounds::binary(), model::VarKind::Integer)
            .unwrap();
        let bvar = bi
            .add_named_var("b", model::Bounds::binary(), model::VarKind::Integer)
            .unwrap();
        let c = bi
            .add_named_var("c", model::Bounds::binary(), model::VarKind::Integer)
            .unwrap();
        let d = bi
            .add_named_var("d", model::Bounds::binary(), model::VarKind::Integer)
            .unwrap();
        bi.add_ge([(a, 2), (bvar, 2), (c, 2), (d, 4)], 5).unwrap();
        bi.add_le([(a, 2), (bvar, 2), (c, 2), (d, 4)], 5).unwrap();
        if idx == 8 {
            let cont = bi.add_continuous(0, 2).unwrap();
            bi.add_ge([(cont, 2), (a, 1)], 1).unwrap();
            bi.set_objective_with_offset(model::Sense::Maximize, [(a, 3), (bvar, 2), (cont, 1)], 3)
                .unwrap();
        } else {
            bi.set_objective(model::Sense::Minimize, [(a, 2), (bvar, 3), (c, 5), (d, 7)])
                .unwrap();
        }
        return (bi.build().unwrap(), false);
    }

    let is_multi = idx >= 4;
    if is_multi {
        let sense0 = if idx.is_multiple_of(2) {
            model::Sense::Maximize
        } else {
            model::Sense::Minimize
        };
        let rule0 = match idx {
            4 => model::HoldRule::Exact,
            5 => model::HoldRule::absolute(2).unwrap(),
            6 => model::HoldRule::RelativeTolerance(options::tolerance_ratio!(1 / 5)),
            _ => model::HoldRule::Exact,
        };
        b.add_level(sense0, [(x0, 5), (x1, 3), (x2, 2)], 4, rule0)
            .unwrap();
        b.add_level(
            model::Sense::Minimize,
            [(c0, 2), (x2, 1), (x0, -2)],
            1,
            model::HoldRule::Exact,
        )
        .unwrap();
        if idx == 9 {
            b.add_tie_coordinate([(x1, 3), (x2, -1)], model::TieDirection::Maximize)
                .unwrap();
        }
    } else {
        let sense = if idx.is_multiple_of(2) {
            model::Sense::Minimize
        } else {
            model::Sense::Maximize
        };
        let w0 = rng.range_i64(2, 6);
        let w1 = rng.range_i64(1, 5);
        let offset = rng.range_i64(-3, 5);
        b.set_objective_with_offset(sense, [(x0, w0), (x1, w1), (x2, 2), (c0, 3)], offset)
            .unwrap();
    }

    (b.build().unwrap(), is_multi)
}

#[test]
fn facade_differential_oracle_32_instances() {
    let mut rng = SplitMix64::new(SUITE_SEED);

    // 1. 12 multi-level + Tolerance + AbsoluteTolerance + TieOrder instances.
    for i in 0..12 {
        let label = format!("lex_tie_{i}");
        let seed = rng.next_u64();
        let (mdl, tie_specs, _) = build_lex_tie_instance(&mut rng, i);

        let min_out = mdl.solve(&minimal_opts(seed)).unwrap();
        let def_out = mdl
            .solve(&options::Options::default().with_seed(seed))
            .unwrap();
        let par_opts = parallel_opts(options::Presolve::Enabled, options::Cuts::Aggressive, seed);
        let par_a = mdl.solve(&par_opts).unwrap();
        let par_b = mdl.solve(&par_opts).unwrap();

        check_outcome_invariants(&label, "minimal", &mdl, &min_out);
        check_outcome_invariants(&label, "default", &mdl, &def_out);
        check_outcome_invariants(&label, "par-a", &mdl, &par_a);
        check_outcome_invariants(&label, "par-b", &mdl, &par_b);

        let s_min = summarize_outcome(&min_out);
        let s_def = summarize_outcome(&def_out);
        let s_par_a = summarize_outcome(&par_a);
        let s_par_b = summarize_outcome(&par_b);

        assert_eq!(
            s_par_a, s_par_b,
            "{label}: 4-worker aggressive repeatability mismatch"
        );
        assert_eq!(s_min.status, s_def.status, "{label}: min vs def status");
        assert_eq!(s_def.status, s_par_a.status, "{label}: def vs par status");

        if s_min.status == solve::Status::Optimal {
            assert_eq!(
                s_min.level_objectives, s_def.level_objectives,
                "{label}: min vs def level_objectives"
            );
            assert_eq!(
                s_def.level_objectives, s_par_a.level_objectives,
                "{label}: def vs par level_objectives"
            );
            assert_eq!(
                s_min.level_bounds, s_par_a.level_bounds,
                "{label}: min vs par level_bounds"
            );
            let tie_min = evaluate_tie_coords(min_out.solution().unwrap(), &tie_specs);
            let tie_def = evaluate_tie_coords(def_out.solution().unwrap(), &tie_specs);
            let tie_par = evaluate_tie_coords(par_a.solution().unwrap(), &tie_specs);
            assert_eq!(tie_min, tie_def, "{label}: min vs def tie vector");
            assert_eq!(tie_def, tie_par, "{label}: def vs par tie vector");
        }
    }

    // 2. 10 IntegralOnly + Fractional LazyFamily instances combined with presolve and cuts.
    let mut lazy_infeas_seen = 0_usize;
    let mut lazy_opt_seen = 0_usize;
    for i in 0..10 {
        let label = format!("lazy_{i}");
        let seed = rng.next_u64();
        let (mdl, checker) = build_lazy_instance(&mut rng, i);

        let min_out = mdl.solve(&minimal_opts(seed)).unwrap();
        let def_out = mdl
            .solve(&options::Options::default().with_seed(seed))
            .unwrap();
        let par_opts = parallel_opts(options::Presolve::Enabled, options::Cuts::Aggressive, seed);
        let par_a = mdl.solve(&par_opts).unwrap();
        let par_b = mdl.solve(&par_opts).unwrap();

        check_outcome_invariants(&label, "minimal", &mdl, &min_out);
        check_outcome_invariants(&label, "default", &mdl, &def_out);
        check_outcome_invariants(&label, "par-a", &mdl, &par_a);
        check_outcome_invariants(&label, "par-b", &mdl, &par_b);

        let s_min = summarize_outcome(&min_out);
        let s_def = summarize_outcome(&def_out);
        let s_par_a = summarize_outcome(&par_a);
        let s_par_b = summarize_outcome(&par_b);

        assert_eq!(s_par_a, s_par_b, "{label}: lazy par repeatability failed");
        assert_eq!(
            s_min.status, s_def.status,
            "{label}: lazy min vs def status"
        );
        assert_eq!(
            s_def.status, s_par_a.status,
            "{label}: lazy def vs par status"
        );

        if s_min.status == solve::Status::Optimal {
            lazy_opt_seen += 1;
            assert!(
                checker(min_out.solution().unwrap()),
                "{label}: minimal solution violated LazyFamily"
            );
            assert!(
                checker(def_out.solution().unwrap()),
                "{label}: default solution violated LazyFamily"
            );
            assert!(
                checker(par_a.solution().unwrap()),
                "{label}: aggressive-par solution violated LazyFamily"
            );
            assert_eq!(
                s_min.level_objectives, s_def.level_objectives,
                "{label}: lazy min vs def objectives"
            );
            assert_eq!(
                s_def.level_objectives, s_par_a.level_objectives,
                "{label}: lazy def vs par objectives"
            );
        } else if s_min.status == solve::Status::Infeasible {
            lazy_infeas_seen += 1;
        }
    }
    assert!(lazy_opt_seen > 0 && lazy_infeas_seen > 0);

    // 3. 10 Certified stress instances agreeing with default & aggressive-parallel & verify_vipr.
    for i in 0..10 {
        let label = format!("cert_{i}");
        let seed = rng.next_u64();
        let (mdl, is_multi) = build_certified_stress_instance(&mut rng, i);

        let def_out = mdl
            .solve(&options::Options::default().with_seed(seed))
            .unwrap();
        let srch_out = mdl
            .solve(&options::Options::search_only().with_seed(seed))
            .unwrap();
        let par_out = mdl
            .solve(&parallel_opts(
                options::Presolve::Enabled,
                options::Cuts::Aggressive,
                seed,
            ))
            .unwrap();

        let exec_mode = if i.is_multiple_of(2) {
            exec::Execution::Inline
        } else {
            exec::Execution::Dedicated(exec::WorkerCount::new(4).unwrap())
        };
        let cert_opts = options::CertifiedOptions::new(options::memory_limit!(64 MiB))
            .with_execution(exec_mode)
            .with_seed(seed);
        let cert_a = mdl.solve_certified(&cert_opts).unwrap();
        let cert_b = mdl.solve_certified(&cert_opts).unwrap();

        check_outcome_invariants(&label, "default", &mdl, &def_out);
        check_outcome_invariants(&label, "search-only", &mdl, &srch_out);
        check_outcome_invariants(&label, "par-agg", &mdl, &par_out);
        check_outcome_invariants(&label, "certified-a", &mdl, &cert_a);
        check_outcome_invariants(&label, "certified-b", &mdl, &cert_b);

        let s_def = summarize_outcome(&def_out);
        let s_srch = summarize_outcome(&srch_out);
        let s_par = summarize_outcome(&par_out);
        let s_ca = summarize_outcome(&cert_a);
        let s_cb = summarize_outcome(&cert_b);

        assert_eq!(s_ca, s_cb, "{label}: certified repeatability mismatch");
        assert_eq!(s_def.status, s_srch.status, "{label}: def vs search status");
        assert_eq!(s_def.status, s_par.status, "{label}: def vs par status");
        assert_eq!(s_def.status, s_ca.status, "{label}: def vs cert status");
        assert_eq!(
            s_def.level_objectives, s_srch.level_objectives,
            "{label}: def vs search level_objectives"
        );
        assert_eq!(
            s_def.level_objectives, s_ca.level_objectives,
            "{label}: def vs cert level_objectives"
        );
        assert_eq!(
            s_par.level_objectives, s_ca.level_objectives,
            "{label}: par vs cert level_objectives"
        );
        if s_def.status == solve::Status::Optimal {
            assert_eq!(
                s_def.level_bounds, s_ca.level_bounds,
                "{label}: def vs cert level_bounds"
            );
        }

        let cert = cert_a.certificate().unwrap();
        #[cfg(not(feature = "vipr"))]
        {
            let _ = is_multi;
            assert!(!cert.is_certified());
        }
        #[cfg(feature = "vipr")]
        {
            assert!(
                cert.is_certified(),
                "{label}: expected certified proof, got uncertified reason {:?}",
                cert.uncertified_reason()
            );
            for lvl in cert_a.levels() {
                assert_eq!(
                    cert.level_status(lvl.level),
                    certificate::LevelCertification::Certified,
                    "{label}: level {:?} uncertified",
                    lvl.level
                );
            }
            if is_multi {
                let dir_a = temp_vipr_path(&format!("{label}-a"));
                let dir_b = temp_vipr_path(&format!("{label}-b"));
                let _ = std::fs::remove_dir_all(&dir_a);
                let _ = std::fs::remove_dir_all(&dir_b);
                cert.write_dir(&dir_a).unwrap();
                cert_b.certificate().unwrap().write_dir(&dir_b).unwrap();
                for lvl_idx in 0..cert_a.levels().len() {
                    let fname = format!("level-{lvl_idx}.vipr");
                    let txt_a = std::fs::read_to_string(dir_a.join(&fname)).unwrap();
                    let txt_b = std::fs::read_to_string(dir_b.join(&fname)).unwrap();
                    assert_eq!(txt_a, txt_b, "{label} {fname}: VIPR proof not repeatable");
                    certificate::verify_vipr(&txt_a)
                        .unwrap_or_else(|err| panic!("{label} {fname}: verify_vipr failed: {err}"));
                }
                let _ = std::fs::remove_dir_all(&dir_a);
                let _ = std::fs::remove_dir_all(&dir_b);
            } else {
                let path_a = temp_vipr_path(&format!("{label}-a.vipr"));
                let path_b = temp_vipr_path(&format!("{label}-b.vipr"));
                let _ = std::fs::remove_file(&path_a);
                let _ = std::fs::remove_file(&path_b);
                cert.write_vipr(&path_a).unwrap();
                cert_b.certificate().unwrap().write_vipr(&path_b).unwrap();
                let txt_a = std::fs::read_to_string(&path_a).unwrap();
                let txt_b = std::fs::read_to_string(&path_b).unwrap();
                let _ = std::fs::remove_file(&path_a);
                let _ = std::fs::remove_file(&path_b);
                assert_eq!(
                    txt_a, txt_b,
                    "{label}: single-level VIPR proof not repeatable"
                );
                certificate::verify_vipr(&txt_a)
                    .unwrap_or_else(|err| panic!("{label}: verify_vipr failed: {err}"));
            }
        }
    }
}
