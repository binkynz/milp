#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::BTreeSet;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero as _;

use milp_core::model::{builder, column, level, problem, row, tie};
use milp_core::{check, clock, domain};
use milp_cuts::cut;
use milp_exact::{integer, number};
use milp_mip::config;
use milp_mip::config::types;
use milp_mip::{metrics, solve};

const SUITE_SEED: u64 = 0x517c_c1b7_2722_0a95;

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

fn all_cut_family_bits() -> u16 {
    let mut bits = 0_u16;
    for slot in cut::SeparatorSlot::ALL {
        bits |= 1_u16 << slot.index();
    }
    bits
}

fn bare_reference_config() -> config::EngineConfig {
    let mut cfg = config::EngineConfig::without_heuristics();
    cfg.relaxation.presolve = config::PresolveConfig::off();
    cfg.relaxation.cuts = config::CutConfig::off();
    cfg.relaxation.lp.simplex_presolve = types::FeatureSwitch::Off;
    cfg.search.symmetry = config::SymmetryConfig::off();
    cfg.search.conflict.switches.proofs = types::FeatureSwitch::Off;
    cfg.search.conflict.switches.objective_prop = types::FeatureSwitch::Off;
    cfg.search.conflict.switches.clauses = types::FeatureSwitch::Off;
    cfg.control.restart.rule = types::RestartRule::Off;
    cfg
}

fn maximal_config(workers: u16, seed: u64) -> config::EngineConfig {
    let mut cfg = config::EngineConfig::default().with_seed(seed);

    cfg.relaxation.presolve = config::PresolveConfig::default();
    cfg.relaxation.presolve.enabled = types::FeatureSwitch::On;
    cfg.relaxation.presolve.strengthen = types::FeatureSwitch::On;
    cfg.relaxation.presolve.structure = types::FeatureSwitch::On;
    cfg.relaxation.presolve.least_removed = types::PerMille::ZERO;
    cfg.relaxation.lp.simplex_presolve = types::FeatureSwitch::On;

    cfg.relaxation.cuts = config::CutConfig::default();
    cfg.relaxation.cuts.policy.enabled = types::FeatureSwitch::On;
    cfg.relaxation.cuts.policy.family_bits = all_cut_family_bits();
    cfg.relaxation.cuts.policy.family_boost = types::CutFamilyBoost::Adaptive {
        compact_row_limit: 512,
        wide_col_min: 10_000,
        wide_row_limit: 2_000,
        flow_row_limit: 2_500,
        flow_col_limit: 10_000,
        implied_col_limit: 20_000,
    };
    cfg.relaxation.cuts.policy.root_fixing = types::FeatureSwitch::On;
    cfg.relaxation.cuts.schedule.node_min_processed = types::NodeCount::new(0).unwrap();
    cfg.relaxation.cuts.schedule.node_shallow_depth = types::DepthBound::new(4).unwrap();
    cfg.relaxation.cuts.schedule.node_parallel_shallow_depth = types::DepthBound::new(4).unwrap();

    cfg.search.conflict.switches.proofs = types::FeatureSwitch::On;
    cfg.search.conflict.switches.objective_prop = types::FeatureSwitch::On;
    cfg.search.conflict.switches.clauses = types::FeatureSwitch::On;
    cfg.search.branch.hybrid = types::HybridBranchMode::Always;

    cfg.search.symmetry.enabled = types::FeatureSwitch::On;
    cfg.search.symmetry.detection_point = types::SymmetryDetectionPoint::Root;
    cfg.search.symmetry.orbitopal = types::FeatureSwitch::On;
    cfg.search.symmetry.lex = types::FeatureSwitch::On;
    cfg.search.symmetry.orbital = types::FeatureSwitch::On;

    cfg.control.restart.rule = types::RestartRule::Bounded {
        max_restarts: 4,
        cooldown_nodes: 2,
        min_fixings: 1,
    };
    cfg.control.restart.scope = types::RestartScope::RestartRoot;
    cfg.control.work.parallel_threshold = types::ParallelThreshold::AlwaysParallel;

    if workers > 1 {
        cfg.runtime.execution =
            types::ExecutionMode::Dedicated(types::WorkerCount::new(workers).unwrap());
        cfg.control.work.slice.epoch_slice = types::PositiveWork::new(128).unwrap();
    } else {
        cfg.runtime.execution = types::ExecutionMode::Inline;
    }

    cfg
}

fn derive_grid(
    col_kinds: &[column::Integrality],
    terms: &[(column::Id, i64)],
    offset: i128,
) -> Option<i128> {
    let mut gcd = 0_u128;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let kind = col_kinds.get(col.slot()).copied()?;
        if kind != column::Integrality::Integer {
            return None;
        }
        gcd = integer::gcd_u128(gcd, i128::from(coeff).unsigned_abs());
    }
    gcd = integer::gcd_u128(gcd, offset.unsigned_abs());
    let step = if gcd == 0 { 1 } else { gcd };
    i128::try_from(step).ok()
}

fn compute_expected_tie_vector(
    prob: &problem::MipProblem,
    values: &[number::Rational],
) -> Vec<number::Rational> {
    let entries = prob.tie().entries();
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
            *slot += BigRational::from_integer(BigInt::from(entry.scale())) * val.to_big_rational();
        }
    }
    acc.into_iter().map(number::Rational::from_big).collect()
}

fn activity_bounds(
    terms: &[(column::Id, i64)],
    cols: &[column::Column],
) -> Option<(Option<i64>, Option<i64>)> {
    let mut lo = Some(0_i128);
    let mut hi = Some(0_i128);
    for &(cid, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let col = cols.get(cid.slot())?;
        let c = i128::from(coeff);
        let term_lo = col
            .lower()
            .finite()
            .and_then(|v| c.checked_mul(i128::from(v)));
        let term_hi = col
            .upper()
            .finite()
            .and_then(|v| c.checked_mul(i128::from(v)));
        let (min_t, max_t) = if coeff > 0 {
            (term_lo, term_hi)
        } else {
            (term_hi, term_lo)
        };
        lo = match (lo, min_t) {
            (Some(a), Some(b)) => a.checked_add(b),
            _ => None,
        };
        hi = match (hi, max_t) {
            (Some(a), Some(b)) => a.checked_add(b),
            _ => None,
        };
    }
    let lo_i64 = match lo {
        Some(v) => Some(i64::try_from(v).ok()?),
        None => None,
    };
    let hi_i64 = match hi {
        Some(v) => Some(i64::try_from(v).ok()?),
        None => None,
    };
    Some((lo_i64, hi_i64))
}

fn add_reachable_row(
    mb: &mut builder::Builder,
    terms: Vec<(column::Id, i64)>,
    range: domain::Range,
    tag: u32,
) -> bool {
    mb.row_domain(terms, range, row::Origin::Model(row::Tag::new(tag)))
        .is_ok()
}

struct LevelSpec {
    offset: i128,
    rule: level::Rule,
    pos: level::Position,
    attach_hold_row: bool,
    level_slot: u32,
}

fn push_level_with_optional_row(
    mb: &mut builder::Builder,
    col_defs: &[column::Column],
    terms: Vec<(column::Id, i64)>,
    spec: LevelSpec,
) {
    let kinds: Vec<column::Integrality> =
        col_defs.iter().map(column::Column::integrality).collect();
    let grid = derive_grid(&kinds, &terms, spec.offset);
    let obj_id = mb.objective(terms.clone()).unwrap();
    let row_id =
        if spec.attach_hold_row && spec.pos == level::Position::Earlier && !terms.is_empty() {
            let mut max_act = 0_i128;
            let mut bounded = true;
            for &(col_id, coeff) in &terms {
                let Some(col_def) = col_defs.get(col_id.slot()) else {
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

    mb.level(level::Level::new(
        obj_id,
        spec.offset,
        grid,
        spec.rule,
        row_id,
        spec.pos,
    ))
    .unwrap();
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RunSummary {
    verdict: solve::LevelVerdict,
    stop_reason: solve::StopReason,
    level_values: Vec<number::Rational>,
    dual_bounds: Vec<Option<number::Rational>>,
    exact_tie: Option<Vec<number::Rational>>,
    primal_values: Option<Vec<number::Rational>>,
    total_raw: u64,
    nodes_processed: u64,
    nodes_branched: u64,
    cuts_generated: u64,
    cuts_applied: u64,
}

fn summarize(out: &solve::SolveOutcome) -> RunSummary {
    RunSummary {
        verdict: out.status.verdict,
        stop_reason: out.status.stop_reason,
        level_values: out.levels.level_values.clone(),
        dual_bounds: out.levels.dual_bounds.clone(),
        exact_tie: out
            .witnesses
            .incumbent
            .as_ref()
            .map(|inc| inc.exact_tie.clone()),
        primal_values: out
            .witnesses
            .incumbent
            .as_ref()
            .map(|inc| inc.candidate.values.clone()),
        total_raw: out.metrics.total_raw(),
        nodes_processed: out.metrics.nodes_processed(),
        nodes_branched: out.metrics.nodes_branched(),
        cuts_generated: out.metrics.cuts_generated(),
        cuts_applied: out.metrics.cuts_applied(),
    }
}

fn verify_outcome(label: &str, mode: &str, prob: &problem::MipProblem, out: &solve::SolveOutcome) {
    assert_eq!(
        out.status.stop_reason,
        solve::StopReason::Completed,
        "{label} [{mode}] did not complete cleanly: {:?}",
        out.status
    );
    match out.status.verdict {
        solve::LevelVerdict::Optimal => {
            let inc = out
                .witnesses
                .incumbent
                .as_ref()
                .unwrap_or_else(|| panic!("{label} [{mode}] Optimal missing incumbent"));
            let checked =
                check::check_problem(prob, &inc.candidate.values, check::CheckMode::Integral)
                    .unwrap_or_else(|err| {
                        panic!("{label} [{mode}] incumbent failed check_problem: {err}")
                    });
            assert_eq!(
                checked, out.levels.level_values,
                "{label} [{mode}] checked level values mismatch"
            );
            let expected_tie = compute_expected_tie_vector(prob, &inc.candidate.values);
            assert_eq!(
                inc.exact_tie, expected_tie,
                "{label} [{mode}] incumbent exact_tie mismatch"
            );
        }
        solve::LevelVerdict::Infeasible => {
            assert!(
                out.witnesses.incumbent.is_none(),
                "{label} [{mode}] Infeasible must have no incumbent"
            );
            assert!(
                out.levels.level_values.is_empty(),
                "{label} [{mode}] Infeasible must have empty level_values"
            );
        }
        solve::LevelVerdict::Unbounded => {
            if let Some(inc) = out.witnesses.incumbent.as_ref() {
                check::check_problem(prob, &inc.candidate.values, check::CheckMode::Integral)
                    .unwrap_or_else(|err| {
                        panic!("{label} [{mode}] unbounded witness failed check_problem: {err}")
                    });
            }
            let rw = out
                .witnesses
                .ray
                .as_ref()
                .unwrap_or_else(|| panic!("{label} [{mode}] Unbounded missing ray"));
            rw.ray
                .check(prob, rw.level, &[], &[])
                .unwrap_or_else(|err| panic!("{label} [{mode}] invalid ray: {err:?}"));
        }
        other => {
            panic!("{label} [{mode}] unexpected verdict: {other:?}");
        }
    }
}

#[derive(Default)]
struct CoverageStats {
    optimal: usize,
    infeasible: usize,
    unbounded: usize,
    bare_nodes: u64,
    max_w1_nodes: u64,
    max_w4_nodes: u64,
    cuts_generated: u64,
    cuts_applied: u64,
    detection_ticks: u64,
    presolve_ticks: u64,
}

fn assert_differential_agreement(
    label: &str,
    prob: &Arc<problem::MipProblem>,
    seed: u64,
    stats: &mut CoverageStats,
) {
    let bare_cfg = bare_reference_config().with_seed(seed);
    let max_w1_cfg = maximal_config(1, seed);
    let max_w4_cfg = maximal_config(4, seed);

    let bare_out = solve::solve(Arc::clone(prob), &bare_cfg).unwrap();
    let w1_a = solve::solve(Arc::clone(prob), &max_w1_cfg).unwrap();
    let w1_b = solve::solve(Arc::clone(prob), &max_w1_cfg).unwrap();
    let w4_a = solve::solve(Arc::clone(prob), &max_w4_cfg).unwrap();
    let w4_b = solve::solve(Arc::clone(prob), &max_w4_cfg).unwrap();

    verify_outcome(label, "bare", prob, &bare_out);
    verify_outcome(label, "max-w1-a", prob, &w1_a);
    verify_outcome(label, "max-w1-b", prob, &w1_b);
    verify_outcome(label, "max-w4-a", prob, &w4_a);
    verify_outcome(label, "max-w4-b", prob, &w4_b);

    let s_bare = summarize(&bare_out);
    let s_w1_a = summarize(&w1_a);
    let s_w1_b = summarize(&w1_b);
    let s_w4_a = summarize(&w4_a);
    let s_w4_b = summarize(&w4_b);

    assert_eq!(
        s_w1_a, s_w1_b,
        "{label}: workers=1 repeatability failed across identical runs"
    );
    assert_eq!(
        s_w4_a, s_w4_b,
        "{label}: workers=4 repeatability failed across identical runs"
    );

    assert_eq!(
        s_bare.verdict, s_w1_a.verdict,
        "{label}: bare vs max-w1 verdict mismatch"
    );
    assert_eq!(
        s_w1_a.verdict, s_w4_a.verdict,
        "{label}: max-w1 vs max-w4 verdict mismatch"
    );
    assert_eq!(
        s_bare.level_values, s_w1_a.level_values,
        "{label}: bare vs max-w1 exact level_values mismatch"
    );
    assert_eq!(
        s_w1_a.level_values, s_w4_a.level_values,
        "{label}: max-w1 vs max-w4 exact level_values mismatch"
    );
    assert_eq!(
        s_bare.exact_tie, s_w1_a.exact_tie,
        "{label}: bare vs max-w1 exact_tie mismatch"
    );
    assert_eq!(
        s_w1_a.exact_tie, s_w4_a.exact_tie,
        "{label}: max-w1 vs max-w4 exact_tie mismatch"
    );
    if s_bare.verdict == solve::LevelVerdict::Optimal {
        assert_eq!(
            s_bare.dual_bounds, s_w1_a.dual_bounds,
            "{label}: bare vs max-w1 dual_bounds mismatch"
        );
        assert_eq!(
            s_w1_a.dual_bounds, s_w4_a.dual_bounds,
            "{label}: max-w1 vs max-w4 dual_bounds mismatch"
        );
    }

    match s_bare.verdict {
        solve::LevelVerdict::Optimal => stats.optimal += 1,
        solve::LevelVerdict::Infeasible => stats.infeasible += 1,
        solve::LevelVerdict::Unbounded => stats.unbounded += 1,
        _ => {}
    }
    stats.bare_nodes += s_bare.nodes_processed;
    stats.max_w1_nodes += s_w1_a.nodes_processed;
    stats.max_w4_nodes += s_w4_a.nodes_processed;
    stats.cuts_generated += s_w1_a.cuts_generated;
    stats.cuts_applied += s_w1_a.cuts_applied;
    stats.detection_ticks += w1_a
        .metrics
        .work
        .global_clock
        .stats()
        .get(clock::CounterFamily::Detection);
    stats.presolve_ticks += w1_a.metrics.phase_raw(metrics::Phase::Presolve);
}

fn gen_mixed_int_continuous(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    let n = rng.range_usize(6, 8);
    let mut mb = builder::Builder::new();
    let mut ids = Vec::with_capacity(n);
    let mut col_defs = Vec::with_capacity(n);

    for pos in 0..n {
        let is_int = pos < n - 2 || (pos + idx).is_multiple_of(2);
        let col = if is_int {
            if idx.is_multiple_of(2) && pos < 4 {
                column::Column::binary().unwrap()
            } else {
                let lo = rng.range_i64(-1, 1);
                let hi = lo + rng.range_i64(3, 6);
                column::Column::bounded(lo, hi, column::Integrality::Integer).unwrap()
            }
        } else {
            let lo = rng.range_i64(0, 1);
            let hi = lo + rng.range_i64(3, 8);
            column::Column::bounded(lo, hi, column::Integrality::Continuous).unwrap()
        };
        ids.push(mb.add_column(col).unwrap());
        col_defs.push(col);
    }

    // Coprime prime weights + continuous slack/couplings force genuine branch-and-cut trees.
    let primes = [7_i64, 11, 13, 17, 19, 23, 29, 31];
    let mut tag = 0_u32;

    let mut knap_terms = Vec::with_capacity(n);
    for (pos, &cid) in ids.iter().enumerate() {
        let p = *primes.get((pos + idx) % primes.len()).unwrap();
        let sign = if pos == n - 1
            && col_defs.get(pos).unwrap().integrality() == column::Integrality::Continuous
        {
            -1
        } else {
            1
        };
        knap_terms.push((cid, sign * p));
    }
    if let Some((Some(lo), Some(hi))) = activity_bounds(&knap_terms, &col_defs) {
        let target = lo + (hi - lo) * 3 / 5;
        if add_reachable_row(&mut mb, knap_terms, domain::Range::AtMost(target), tag) {
            tag += 1;
        }
    }

    // Second conflicting coprime constraint to create deep fractional LP gaps & conflict clauses.
    let mut rev_terms = Vec::with_capacity(n);
    for (pos, &cid) in ids.iter().enumerate() {
        let p = *primes.get((n - 1 - pos + idx * 3) % primes.len()).unwrap();
        rev_terms.push((cid, p));
    }
    if let Some((Some(lo), Some(hi))) = activity_bounds(&rev_terms, &col_defs) {
        let rhs_lo = lo + (hi - lo) / 3;
        let rhs_hi = lo + (hi - lo) * 2 / 3;
        let range = if idx == 7 {
            // Deliberately tight band to test cross-row infeasibility vs hard feasible.
            domain::Range::between(rhs_hi + 2, hi).unwrap()
        } else {
            domain::Range::between(rhs_lo, rhs_hi.max(rhs_lo)).unwrap()
        };
        if add_reachable_row(&mut mb, rev_terms, range, tag) {
            tag += 1;
        }
    }

    // Additional random sparse rows.
    let num_rows = rng.range_usize(3, 5);
    for r in 0..num_rows {
        let mut terms = Vec::new();
        for &cid in &ids {
            if rng.coin(3, 5) {
                let c = rng.range_i64(-6, 7);
                if c != 0 {
                    terms.push((cid, c));
                }
            }
        }
        if terms.is_empty() {
            let cid = *ids.get(r % n).unwrap();
            terms.push((cid, 3));
        }
        let Some((Some(lo), Some(hi))) = activity_bounds(&terms, &col_defs) else {
            continue;
        };
        let span = (hi - lo).max(1);
        let mid = lo + span / 2;
        let range = match r % 3 {
            0 => domain::Range::AtMost(mid + rng.range_i64(0, 4).min(hi - mid)),
            1 => domain::Range::AtLeast(mid - rng.range_i64(0, 4).min(mid - lo)),
            _ => {
                let r_lo = (mid - span / 3).max(lo);
                let r_hi = (mid + span / 3).min(hi);
                domain::Range::between(r_lo, r_hi.max(r_lo)).unwrap()
            }
        };
        if add_reachable_row(&mut mb, terms, range, tag) {
            tag += 1;
        }
    }

    if idx >= 8 {
        let mut mb3 = builder::Builder::new();
        let mut q_ids = Vec::with_capacity(8);
        let mut q_defs = Vec::with_capacity(8);
        for pos in 0..8 {
            let col = if pos == 7 && idx == 9 {
                column::Column::bounded(0, 2, column::Integrality::Continuous).unwrap()
            } else {
                column::Column::binary().unwrap()
            };
            q_ids.push(mb3.add_column(col).unwrap());
            q_defs.push(col);
        }
        let (a, b, c, d, e, f, g, h) = (
            *q_ids.first().unwrap(),
            *q_ids.get(1).unwrap(),
            *q_ids.get(2).unwrap(),
            *q_ids.get(3).unwrap(),
            *q_ids.get(4).unwrap(),
            *q_ids.get(5).unwrap(),
            *q_ids.get(6).unwrap(),
            *q_ids.get(7).unwrap(),
        );
        // 3-XOR / parity triangle:
        // a + b + d - 2*e == 1
        // b + c + d - 2*f == 1
        // a + c - 2*g == 1 (for idx == 8 -> infeasible!) or == 0 (for idx == 9 -> feasible!)
        mb3.row_domain(
            vec![(a, 1), (b, 1), (d, 1), (e, -2)],
            domain::Range::Equal(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        mb3.row_domain(
            vec![(b, 1), (c, 1), (d, 1), (f, -2)],
            domain::Range::Equal(1),
            row::Origin::Model(row::Tag::new(1)),
        )
        .unwrap();
        mb3.row_domain(
            vec![(a, 1), (c, 1), (g, -2)],
            domain::Range::Equal(if idx == 8 { 1 } else { 0 }),
            row::Origin::Model(row::Tag::new(2)),
        )
        .unwrap();
        mb3.row_domain(
            vec![(a, 1), (b, 1), (c, 1), (d, 1), (h, -1)],
            domain::Range::AtMost(3),
            row::Origin::Model(row::Tag::new(3)),
        )
        .unwrap();
        let obj_t = vec![(a, -3), (b, -5), (c, -7), (d, -11), (h, 2)];
        push_level_with_optional_row(
            &mut mb3,
            &q_defs,
            obj_t,
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: level::Position::Last,
                attach_hold_row: false,
                level_slot: 0,
            },
        );
        return Arc::new(mb3.build());
    }

    let obj_only_int = idx.is_multiple_of(3);
    let mut obj_terms = Vec::new();
    for (pos, &cid) in ids.iter().enumerate() {
        let kind = col_defs.get(pos).unwrap().integrality();
        if obj_only_int && kind != column::Integrality::Integer {
            continue;
        }
        let coeff = rng.range_i64(-15, 15);
        if coeff != 0 {
            obj_terms.push((cid, coeff));
        }
    }
    if obj_terms.is_empty() {
        obj_terms.push((*ids.first().unwrap(), -5));
    }
    let offset = i128::from(rng.range_i64(-7, 7));
    push_level_with_optional_row(
        &mut mb,
        &col_defs,
        obj_terms,
        LevelSpec {
            offset,
            rule: level::Rule::Exact,
            pos: level::Position::Last,
            attach_hold_row: false,
            level_slot: 0,
        },
    );

    Arc::new(mb.build())
}

fn gen_free_and_wide(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    let n = rng.range_usize(4, 7);
    let mut mb = builder::Builder::new();
    let mut ids = Vec::with_capacity(n);
    let mut col_defs = Vec::with_capacity(n);

    // Column 0..2: integer bounded (or wide finite box).
    // Column 2..n: includes Side::Free on lower, upper, or both sides.
    let wide_case = idx.is_multiple_of(3);
    let unbounded_case = idx == 9;

    for pos in 0..n {
        let col = if pos == 0 {
            column::Column::bounded(0, 1, column::Integrality::Integer).unwrap()
        } else if pos == 1 && wide_case {
            let wide_hi = 1_i64 << rng.range_i64(28, 36);
            let wide_lo = if rng.coin(1, 2) { -wide_hi } else { 0 };
            let kind = if rng.coin(1, 2) {
                column::Integrality::Integer
            } else {
                column::Integrality::Continuous
            };
            column::Column::bounded(wide_lo, wide_hi, kind).unwrap()
        } else if pos == 2 {
            let lo_side = if rng.coin(1, 2) || unbounded_case {
                column::Side::Free
            } else {
                column::Side::Finite(-5)
            };
            let hi_side = if lo_side.is_free() && !unbounded_case && rng.coin(1, 2) {
                column::Side::Finite(12)
            } else {
                column::Side::Free
            };
            let kind = if pos.is_multiple_of(2) {
                column::Integrality::Integer
            } else {
                column::Integrality::Continuous
            };
            column::Column::sided(lo_side, hi_side, kind).unwrap()
        } else if pos == 3 && !wide_case {
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap()
        } else {
            let kind = if rng.coin(2, 3) {
                column::Integrality::Integer
            } else {
                column::Integrality::Continuous
            };
            column::Column::bounded(0, rng.range_i64(2, 6), kind).unwrap()
        };
        ids.push(mb.add_column(col).unwrap());
        col_defs.push(col);
    }

    let c0 = *ids.first().unwrap();
    let c1 = *ids.get(1).unwrap();
    let c2 = *ids.get(2).unwrap();
    let mut tag = 0_u32;

    if unbounded_case {
        // Guaranteed feasible integer point + unbounded recession ray along c2 -> +inf.
        let _ = add_reachable_row(
            &mut mb,
            vec![(c0, 2), (c1, 2)],
            domain::Range::AtMost(3),
            tag,
        );
        tag += 1;
        let _ = add_reachable_row(&mut mb, vec![(c2, 1)], domain::Range::AtLeast(1), tag);
        let obj_terms = vec![(c0, -3), (c2, -1)];
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            obj_terms,
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: level::Position::Last,
                attach_hold_row: false,
                level_slot: 0,
            },
        );
        return Arc::new(mb.build());
    }

    if wide_case {
        // Link wide column c1 to bounded columns so exact big-integer / steering arithmetic is exercised.
        let scale_a = rng.range_i64(1, 3);
        let shift = rng.range_i64(1, 5);
        let _ = add_reachable_row(
            &mut mb,
            vec![(c1, 1), (c0, -(1_i64 << 26))],
            domain::Range::AtMost(shift * scale_a),
            tag,
        );
        tag += 1;
        let _ = add_reachable_row(&mut mb, vec![(c1, 1)], domain::Range::AtLeast(-1_000), tag);
        tag += 1;
    }

    // Bind free variable(s) via equality / opposing inequalities so the overall MIP is bounded.
    let rhs_eq = rng.range_i64(-3, 4);
    let a0 = rng.range_i64(1, 4);
    let a1 = if wide_case { 0 } else { rng.range_i64(-3, 3) };
    let mut eq_terms = vec![(c2, 1), (c0, -a0)];
    if a1 != 0 {
        eq_terms.push((c1, a1));
    }
    let _ = add_reachable_row(&mut mb, eq_terms, domain::Range::Equal(rhs_eq), tag);
    tag += 1;

    if n >= 4 && !wide_case {
        let c3 = *ids.get(3).unwrap();
        let _ = add_reachable_row(
            &mut mb,
            vec![(c3, 1), (c2, -2), (c0, 3)],
            domain::Range::Between(domain::Between::new(-4, 7).unwrap()),
            tag,
        );
        tag += 1;
    }

    // Extra branching rows on remaining bounded variables.
    for r in 0_usize..3 {
        let mut terms = Vec::new();
        for (pos, &cid) in ids.iter().enumerate() {
            if col_defs.get(pos).unwrap().finite().is_some()
                && (!wide_case || pos != 1)
                && rng.coin(2, 3)
            {
                let coeff = rng.range_i64(-3, 4);
                if coeff != 0 {
                    terms.push((cid, coeff));
                }
            }
        }
        if terms.is_empty() {
            terms.push((c0, 2));
        }
        if let Some((Some(lo), Some(hi))) = activity_bounds(&terms, &col_defs) {
            let mid = lo + (hi - lo) / 2;
            let range = if r.is_multiple_of(2) {
                domain::Range::AtMost(mid + 1)
            } else {
                domain::Range::AtLeast(mid - 1)
            };
            if add_reachable_row(&mut mb, terms, range, tag) {
                tag += 1;
            }
        }
    }

    let mut obj_terms = vec![(c0, rng.range_i64(-7, -1)), (c2, rng.range_i64(-4, 4))];
    if wide_case {
        obj_terms.push((c1, rng.range_i64(-2, 2)));
    }
    if n >= 4 && !wide_case {
        obj_terms.push((*ids.get(3).unwrap(), rng.range_i64(-3, 3)));
    }
    obj_terms.retain(|&(_, c)| c != 0);
    push_level_with_optional_row(
        &mut mb,
        &col_defs,
        obj_terms,
        LevelSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Last,
            attach_hold_row: false,
            level_slot: 0,
        },
    );

    Arc::new(mb.build())
}

fn gen_shifted_flow_outflow_clean(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    // 6-8 variables: 3 binaries + 3..5 continuous/integer flow vars with shifted outflow VUB (lo < eff_u0)
    // and/or VLB, plus coupled capacity/knapsack inequalities forcing fractional LP + Flow cuts + B&B.
    let mut mb = builder::Builder::new();
    let has_fourth_flow = idx.is_multiple_of(2);
    let y0 = mb.add_column(column::Column::binary().unwrap()).unwrap();
    let y1 = mb.add_column(column::Column::binary().unwrap()).unwrap();
    let y2 = mb.add_column(column::Column::binary().unwrap()).unwrap();

    let lo0 = rng.range_i64(-2, 2);
    let eff_u0 = lo0 + rng.range_i64(2, 6);
    let u_diff0 = rng.range_i64(5, 13);
    let hi0 = eff_u0 + u_diff0;
    let kind0 = if idx.is_multiple_of(3) {
        column::Integrality::Integer
    } else {
        column::Integrality::Continuous
    };
    let x0 = mb
        .add_column(column::Column::bounded(lo0, hi0, kind0).unwrap())
        .unwrap();

    let lo1 = rng.range_i64(0, 2);
    let eff_u1 = lo1 + rng.range_i64(1, 4);
    let u_diff1 = rng.range_i64(7, 15);
    let hi1 = eff_u1 + u_diff1;
    let kind1 = if idx % 4 == 1 {
        column::Integrality::Integer
    } else {
        column::Integrality::Continuous
    };
    let x1 = mb
        .add_column(column::Column::bounded(lo1, hi1, kind1).unwrap())
        .unwrap();

    let cap2 = rng.range_i64(7, 13);
    let shift2 = rng.range_i64(1, 3);
    let x2 = mb
        .add_column(
            column::Column::bounded(0, shift2 + cap2, column::Integrality::Continuous).unwrap(),
        )
        .unwrap();

    let x3 = if has_fourth_flow {
        Some(
            mb.add_column(
                column::Column::bounded(0, rng.range_i64(6, 12), column::Integrality::Integer)
                    .unwrap(),
            )
            .unwrap(),
        )
    } else {
        None
    };

    let mut tag = 0_u32;
    // Outflow VUB on x0 (`lo0 < eff_u0`), complemented on idx % 3 == 2.
    if idx % 3 == 2 {
        mb.row_domain(
            vec![(x0, 1), (y0, u_diff0)],
            domain::Range::AtMost(eff_u0 + u_diff0),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
    } else {
        mb.row_domain(
            vec![(x0, 1), (y0, -u_diff0)],
            domain::Range::AtMost(eff_u0),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
    }
    tag += 1;

    // Optional VLB on outflow x0.
    if idx % 2 == 1 {
        let l_diff = rng.range_i64(1, 3);
        mb.row_domain(
            vec![(x0, 1), (y0, -l_diff)],
            domain::Range::AtLeast(lo0),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
        tag += 1;
    }

    // Inflow VUBs on x1, x2, and optional second outflow x3.
    mb.row_domain(
        vec![(x1, 1), (y1, -u_diff1)],
        domain::Range::AtMost(eff_u1),
        row::Origin::Model(row::Tag::new(tag)),
    )
    .unwrap();
    tag += 1;

    mb.row_domain(
        vec![(x2, 1), (y2, -cap2)],
        domain::Range::AtMost(shift2),
        row::Origin::Model(row::Tag::new(tag)),
    )
    .unwrap();
    tag += 1;

    let mut flow_terms = vec![(x1, 1), (x2, 1), (x0, -1)];
    if let Some(x3_id) = x3 {
        // Outflow VUB on integer x3 using y2 (with shift > 0 so lo=0 < eff_u0!).
        mb.row_domain(
            vec![(x3_id, 1), (y2, -4)],
            domain::Range::AtMost(2),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
        tag += 1;
        flow_terms.push((x3_id, -1));
    }

    let flow_rhs = rng.range_i64(3, 8);
    mb.row_domain(
        flow_terms,
        domain::Range::AtMost(flow_rhs),
        row::Origin::Model(row::Tag::new(tag)),
    )
    .unwrap();
    tag += 1;

    // Non-TU binary cardinality + demand forcing fractional binary LP.
    mb.row_domain(
        vec![(x1, 1), (x2, 1)],
        domain::Range::AtLeast(rng.range_i64(5, 9)),
        row::Origin::Model(row::Tag::new(tag)),
    )
    .unwrap();
    tag += 1;

    mb.row_domain(
        vec![(y0, 2), (y1, 2), (y2, 2)],
        domain::Range::AtLeast(3),
        row::Origin::Model(row::Tag::new(tag)),
    )
    .unwrap();

    let mut obj_terms = vec![
        (y0, rng.range_i64(5, 13)),
        (y1, rng.range_i64(6, 17)),
        (y2, rng.range_i64(7, 15)),
        (x0, rng.range_i64(2, 4)),
        (x1, rng.range_i64(-5, -1)),
        (x2, rng.range_i64(-5, -1)),
    ];
    if let Some(x3_id) = x3 {
        obj_terms.push((x3_id, rng.range_i64(1, 3)));
    }
    let obj = mb.objective(obj_terms).unwrap();
    mb.level(level::Level::new(
        obj,
        0,
        None,
        level::Rule::Exact,
        None,
        level::Position::Last,
    ))
    .unwrap();

    Arc::new(mb.build())
}

fn gen_parallel_substitution_zero_cancel(
    rng: &mut SplitMix64,
    idx: usize,
) -> Arc<problem::MipProblem> {
    // Construct parallel and near-parallel columns plus equality substitutions that cancel out
    // objective and constraint terms (`prepare_patch` zero-cancellation + parallel column merging).
    let mut mb = builder::Builder::new();
    let kind_sub = if idx.is_multiple_of(3) {
        column::Integrality::Continuous
    } else {
        column::Integrality::Integer
    };
    let x0 = mb.add_column(column::Column::binary().unwrap()).unwrap();
    let x1 = mb.add_column(column::Column::binary().unwrap()).unwrap();
    let x2 = mb
        .add_column(column::Column::bounded(0, 3, column::Integrality::Integer).unwrap())
        .unwrap();
    let s = mb
        .add_column(column::Column::bounded(-10, 10, kind_sub).unwrap())
        .unwrap();
    let z = mb
        .add_column(column::Column::bounded(0, 4, column::Integrality::Integer).unwrap())
        .unwrap();
    let w = mb.add_column(column::Column::binary().unwrap()).unwrap();

    let k = rng.range_i64(1, 3);
    let m = rng.range_i64(1, 3);
    let eq_rhs = rng.range_i64(-1, 2);
    // Substitution row: s == k * x0 + k * x1 + m * z - eq_rhs (or s - k*x0 - k*x1 - m*z = -eq_rhs).
    mb.row_domain(
        vec![(s, 1), (x0, -k), (x1, -k), (z, -m)],
        domain::Range::Equal(eq_rhs),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();

    // Parallel column support on (x0, x1) before/after substitution.
    let a = rng.range_i64(1, 4);
    let b = rng.range_i64(1, 4);
    mb.row_domain(
        vec![(x0, a), (x1, a), (x2, b), (w, 2)],
        domain::Range::AtMost(a + b + 2),
        row::Origin::Model(row::Tag::new(1)),
    )
    .unwrap();

    // Second row where substituting `s` cancels `x0` or creates near-parallel columns.
    let c_extra = rng.range_i64(1, 3);
    mb.row_domain(
        vec![(s, 1), (x0, -k), (x2, 2), (w, -c_extra)],
        domain::Range::AtLeast(eq_rhs + 1),
        row::Origin::Model(row::Tag::new(2)),
    )
    .unwrap();

    // Row coupling z and w.
    mb.row_domain(
        vec![(z, 2), (w, 3), (x2, 1)],
        domain::Range::Between(domain::Between::new(1, 8).unwrap()),
        row::Origin::Model(row::Tag::new(3)),
    )
    .unwrap();

    // Objective carefully engineered so substituting `s` cancels x0's (and/or x1's) coefficient to ZERO!
    let c_s = rng.range_i64(2, 5);
    let c_x0 = -c_s * k; // cancels `s`'s `k * x0` term to 0!
    let c_x1 = if idx.is_multiple_of(2) {
        -c_s * k
    } else {
        -c_s * k + 1
    };
    let c_z = rng.range_i64(-3, 3);
    let mut obj_terms = vec![(s, c_s), (x0, c_x0), (x1, c_x1), (x2, -3), (w, -4)];
    if c_z != 0 {
        obj_terms.push((z, c_z));
    }
    let col_defs: Vec<column::Column> = mb
        .clone()
        .build()
        .columns()
        .iter()
        .map(|(_, c)| *c)
        .collect();
    let grid = derive_grid(
        &col_defs
            .iter()
            .map(column::Column::integrality)
            .collect::<Vec<_>>(),
        &obj_terms,
        0,
    );

    if idx % 2 == 1 {
        // Two-level variant so multi-objective `Objective::prepare_patch` cancels level 0 while
        // keeping level 1 non-zero!
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            obj_terms,
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: level::Position::Earlier,
                attach_hold_row: true,
                level_slot: 0,
            },
        );
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            vec![(x0, 2), (x1, -3), (w, 1)],
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: level::Position::Last,
                attach_hold_row: false,
                level_slot: 1,
            },
        );
    } else {
        let obj = mb.objective(obj_terms).unwrap();
        mb.level(level::Level::new(
            obj,
            0,
            grid,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
    }

    Arc::new(mb.build())
}

fn gen_multilevel_and_tie(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    let n = rng.range_usize(6, 8);
    let mut mb = builder::Builder::new();
    let mut ids = Vec::with_capacity(n);
    let mut col_defs = Vec::with_capacity(n);

    // Keep columns 0..n-1 integer with small finite boxes (for TieOrder), optional last col continuous.
    let has_cont = idx.is_multiple_of(3);
    for pos in 0..n {
        let col = if has_cont && pos == n - 1 {
            column::Column::bounded(0, 6, column::Integrality::Continuous).unwrap()
        } else if pos < 3 {
            column::Column::binary().unwrap()
        } else {
            column::Column::bounded(0, rng.range_i64(2, 5), column::Integrality::Integer).unwrap()
        };
        ids.push(mb.add_column(col).unwrap());
        col_defs.push(col);
    }

    let mut tag = 0_u32;
    // Non-TU fractional-inducing constraint leaving multiple optimal solutions on the face.
    let sum_terms: Vec<(column::Id, i64)> = ids.iter().map(|&cid| (cid, 2)).collect();
    if let Some((Some(lo), Some(hi))) = activity_bounds(&sum_terms, &col_defs) {
        let target = lo + (hi - lo) / 2;
        // Make target odd if possible so 2*sum <= odd forces fractional LP!
        let odd_target = if target.rem_euclid(2) == 0 && target > lo {
            target - 1
        } else {
            target
        };
        if add_reachable_row(&mut mb, sum_terms, domain::Range::AtMost(odd_target), tag) {
            tag += 1;
        }
    }
    for r in 0..3 {
        let mut terms = Vec::new();
        for &cid in &ids {
            if rng.coin(2, 3) {
                let coeff = rng.range_i64(-3, 5);
                if coeff != 0 {
                    terms.push((cid, coeff));
                }
            }
        }
        if terms.is_empty() {
            terms.push((*ids.get(r % n).unwrap(), 1));
        }
        if let Some((Some(lo), Some(hi))) = activity_bounds(&terms, &col_defs) {
            let mid = lo + (hi - lo) / 2;
            let range = match r % 3 {
                0 => domain::Range::AtMost(mid + 2),
                1 => domain::Range::AtLeast(mid - 1),
                _ => domain::Range::AtMost(hi),
            };
            if add_reachable_row(&mut mb, terms, range, tag) {
                tag += 1;
            }
        }
    }

    // 2 or 3 objective levels mixing Exact, Tolerance, AbsoluteRatio.
    let num_levels = if idx.is_multiple_of(2) { 2 } else { 3 };
    for lvl_slot in 0..num_levels {
        let mut obj_terms = Vec::new();
        if lvl_slot == 0 {
            // Level 0 uses shared/tied weights across the first 4 vars so many points tie!
            for (pos, &cid) in ids.iter().enumerate() {
                if pos < 4 {
                    obj_terms.push((cid, -2));
                } else if rng.coin(1, 2) {
                    let c = rng.range_i64(-3, 3);
                    if c != 0 {
                        obj_terms.push((cid, c));
                    }
                }
            }
        } else {
            for &cid in &ids {
                if rng.coin(2, 3) {
                    let c = rng.range_i64(-4, 4);
                    if c != 0 {
                        obj_terms.push((cid, c));
                    }
                }
            }
        }
        if obj_terms.is_empty() {
            obj_terms.push((*ids.first().unwrap(), 1));
        }
        let is_last = lvl_slot + 1 == num_levels;
        let pos = if is_last {
            level::Position::Last
        } else {
            level::Position::Earlier
        };
        let rule = if is_last {
            level::Rule::Exact
        } else {
            match (idx + lvl_slot) % 3 {
                0 => level::Rule::Exact,
                1 => level::Rule::Tolerance {
                    numerator: u32::try_from(rng.range_i64(1, 2)).unwrap(),
                    denominator: u32::try_from(rng.range_i64(4, 10)).unwrap(),
                },
                _ => level::Rule::AbsoluteRatio {
                    numerator: i128::from(rng.range_i64(1, 3)),
                    denominator: i128::from(rng.range_i64(2, 4)),
                },
            }
        };
        let offset = i128::from(rng.range_i64(-4, 4));
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            obj_terms,
            LevelSpec {
                offset,
                rule,
                pos,
                attach_hold_row: idx.is_multiple_of(2),
                level_slot: u32::try_from(lvl_slot).unwrap(),
            },
        );
    }

    // TieOrder over integer finite columns:
    // Mix bit-packed `1 << 40`, duplicate (coord, col) entries, and non-superincreasing carries!
    let int_ids: Vec<column::Id> = ids
        .iter()
        .copied()
        .filter(|&cid| {
            col_defs.get(cid.slot()).is_some_and(|c| {
                c.integrality() == column::Integrality::Integer && c.finite().is_some()
            })
        })
        .collect();

    if let (Some(&t0), Some(&t1), Some(&t2)) = (int_ids.first(), int_ids.get(1), int_ids.get(2)) {
        let c0 = tie::Coordinate::new(0);
        let c1 = tie::Coordinate::new(1);
        match idx % 4 {
            0 => {
                // Bit-packed `1 << 40` + lower bit scales + duplicate entry on t0.
                mb.tie(tie::Entry::new(c0, t0, 1_i64 << 40)).unwrap();
                mb.tie(tie::Entry::new(c0, t0, 1_i64 << 20)).unwrap();
                mb.tie(tie::Entry::new(c0, t1, -(1_i64 << 20))).unwrap();
                mb.tie(tie::Entry::new(c0, t2, 7)).unwrap();
                mb.tie(tie::Entry::new(c1, t1, -1)).unwrap();
            }
            1 => {
                // Non-superincreasing carry: 4 * (1 << 39) > (1 << 40) when bounds >= 1 or across 3 terms!
                mb.tie(tie::Entry::new(c0, t0, 1_i64 << 40)).unwrap();
                mb.tie(tie::Entry::new(c0, t1, (1_i64 << 39) + (1_i64 << 38)))
                    .unwrap();
                mb.tie(tie::Entry::new(c0, t2, 1_i64 << 39)).unwrap();
                if let Some(&t3) = int_ids.get(3) {
                    mb.tie(tie::Entry::new(c0, t3, 3)).unwrap();
                }
                mb.tie(tie::Entry::new(c1, t2, 1)).unwrap();
            }
            2 => {
                // Duplicate cancelling entries + mixed signs across coordinates.
                mb.tie(tie::Entry::new(c0, t0, 5)).unwrap();
                mb.tie(tie::Entry::new(c0, t0, -5)).unwrap();
                mb.tie(tie::Entry::new(c0, t1, -(1_i64 << 40))).unwrap();
                mb.tie(tie::Entry::new(c1, t0, 1)).unwrap();
                mb.tie(tie::Entry::new(c1, t2, -2)).unwrap();
            }
            _ => {
                // Non-superincreasing small-gcd carry scaled past MAX_TIE_WINDOW_COEFF (100, 60, 50) * 2^20.
                mb.tie(tie::Entry::new(c0, t0, 100 * (1_i64 << 20)))
                    .unwrap();
                mb.tie(tie::Entry::new(c0, t1, 60 * (1_i64 << 20))).unwrap();
                mb.tie(tie::Entry::new(c0, t2, 50 * (1_i64 << 20))).unwrap();
                mb.tie(tie::Entry::new(c1, t0, -1)).unwrap();
                mb.tie(tie::Entry::new(c1, t1, 2)).unwrap();
            }
        }
    }

    Arc::new(mb.build())
}

fn gen_symmetric_model(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    // Symmetric matrix / pigeonhole / multi-group block structure, with and without TieOrder.
    if idx == 10 {
        // Asymmetric subset-sum modulo two symmetric 3-variable binary orbits plus 2 selectors:
        // 10*(a0+a1+a2) + 14*(b0+b1+b2) + 3*z0 + 5*z1 == 21 (x in [0,1]):
        // 21-0=21, 21-3=18, 21-5=16, 21-8=13 -> none achievable as 10*A + 14*B!
        // Presolve GCD is 1, LP is fractional at root, forcing B&B + symmetry + 1-UIP conflicts.
        let mut mb = builder::Builder::new();
        let a: Vec<column::Id> = (0..3)
            .map(|_| mb.add_column(column::Column::binary().unwrap()).unwrap())
            .collect();
        let b: Vec<column::Id> = (0..3)
            .map(|_| mb.add_column(column::Column::binary().unwrap()).unwrap())
            .collect();
        let z0 = mb.add_column(column::Column::binary().unwrap()).unwrap();
        let z1 = mb.add_column(column::Column::binary().unwrap()).unwrap();
        let mut defs = Vec::with_capacity(8);
        defs.extend(std::iter::repeat_n(column::Column::binary().unwrap(), 8));
        let mut terms: Vec<(column::Id, i64)> = Vec::new();
        terms.extend(a.iter().map(|&c| (c, 10)));
        terms.extend(b.iter().map(|&c| (c, 14)));
        terms.push((z0, 3));
        terms.push((z1, 5));
        mb.row_domain(
            terms,
            domain::Range::Equal(21),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let mut obj: Vec<(column::Id, i64)> = Vec::new();
        obj.extend(a.iter().map(|&c| (c, -1)));
        obj.extend(b.iter().map(|&c| (c, -2)));
        obj.push((z0, -1));
        obj.push((z1, -1));
        push_level_with_optional_row(
            &mut mb,
            &defs,
            obj,
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: level::Position::Last,
                attach_hold_row: false,
                level_slot: 0,
            },
        );
        return Arc::new(mb.build());
    }
    let with_tie = idx % 2 == 1;
    let mut mb = builder::Builder::new();
    let sym_count = rng.range_usize(6, 8);
    let hi_bound = if idx.is_multiple_of(3) { 3 } else { 1 };
    let mut sym_cols = Vec::with_capacity(sym_count);
    let mut col_defs = Vec::new();

    for _ in 0..sym_count {
        let col = column::Column::bounded(0, hi_bound, column::Integrality::Integer).unwrap();
        sym_cols.push(mb.add_column(col).unwrap());
        col_defs.push(col);
    }

    let extra_cont = idx.is_multiple_of(4);
    let cont_col = if extra_cont {
        let col = column::Column::bounded(0, 4, column::Integrality::Continuous).unwrap();
        let id = mb.add_column(col).unwrap();
        col_defs.push(col);
        Some(id)
    } else {
        None
    };

    // Non-TU odd-right-hand-side symmetric constraint forces branching in pure B&B and triggers
    // symmetry breaking + cuts + conflict learning when combined with bounds.
    let mut row0_terms: Vec<(column::Id, i64)> = sym_cols.iter().map(|&c| (c, 2)).collect();
    if let Some(cc) = cont_col {
        row0_terms.push((cc, -1));
    }
    let cap0 = i64::try_from(sym_count).unwrap() * hi_bound + 1;
    mb.row_domain(
        row0_terms,
        domain::Range::AtMost(cap0),
        row::Origin::Model(row::Tag::new(0)),
    )
    .unwrap();

    let mut tag = 1_u32;
    if idx % 3 == 1 {
        // 2-row block / orbitopal structure + non-TU sum constraint on halves.
        for pair in sym_cols.chunks(2) {
            if let [a, b] = pair {
                mb.row_domain(
                    vec![(*a, 1), (*b, 1)],
                    domain::Range::AtMost(hi_bound),
                    row::Origin::Model(row::Tag::new(tag)),
                )
                .unwrap();
                tag += 1;
            }
        }
    } else if idx % 3 == 2 {
        // Odd-cycle / pigeonhole-style symmetric graph.
        let rhs_cyc = if idx == 8 {
            let all: Vec<(column::Id, i64)> = sym_cols.iter().map(|&c| (c, 1)).collect();
            let min_need = i64::try_from(sym_count / 2 + 1).unwrap();
            mb.row_domain(
                all,
                domain::Range::AtLeast(min_need),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
            tag += 1;
            1
        } else {
            hi_bound
        };
        for pos in 0..sym_count {
            let a = *sym_cols.get(pos).unwrap();
            let b = *sym_cols.get((pos + 1) % sym_count).unwrap();
            mb.row_domain(
                vec![(a, 1), (b, 1)],
                domain::Range::AtMost(rhs_cyc),
                row::Origin::Model(row::Tag::new(tag)),
            )
            .unwrap();
            tag += 1;
        }
    } else {
        // General-integer symmetric knapsack + lower capacity: hard to close at root without branching.
        let all: Vec<(column::Id, i64)> = sym_cols.iter().map(|&c| (c, 1)).collect();
        let min_sum = i64::try_from(sym_count).unwrap() * hi_bound / 2;
        mb.row_domain(
            all,
            domain::Range::AtLeast(min_sum),
            row::Origin::Model(row::Tag::new(tag)),
        )
        .unwrap();
    }

    // Identical objective weights across symmetric columns.
    let w_sym = rng.range_i64(-5, -1);
    let mut obj_terms: Vec<(column::Id, i64)> = sym_cols.iter().map(|&c| (c, w_sym)).collect();
    if let Some(cc) = cont_col {
        obj_terms.push((cc, 2));
    }

    if idx.is_multiple_of(5) {
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            obj_terms,
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: level::Position::Earlier,
                attach_hold_row: true,
                level_slot: 0,
            },
        );
        let l1_terms: Vec<(column::Id, i64)> = sym_cols.iter().map(|&c| (c, 1)).collect();
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            l1_terms,
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: level::Position::Last,
                attach_hold_row: false,
                level_slot: 1,
            },
        );
    } else {
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            obj_terms,
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: level::Position::Last,
                attach_hold_row: false,
                level_slot: 0,
            },
        );
    }

    if with_tie {
        let coord0 = tie::Coordinate::new(0);
        let coord1 = tie::Coordinate::new(1);
        for (pos, &c) in sym_cols.iter().enumerate() {
            if pos == 0 {
                mb.tie(tie::Entry::new(coord0, c, 1_i64 << 40)).unwrap();
            } else if pos == 1 {
                mb.tie(tie::Entry::new(coord0, c, -(1_i64 << 20))).unwrap();
            } else if pos == 2 {
                mb.tie(tie::Entry::new(
                    coord1,
                    c,
                    if idx % 4 == 1 { 1 } else { -1 },
                ))
                .unwrap();
            }
        }
    }

    Arc::new(mb.build())
}

#[test]
fn bare_vs_maximal_differential_oracle_64_instances() {
    let mut rng = SplitMix64::new(SUITE_SEED);
    let mut instances: Vec<(String, Arc<problem::MipProblem>)> = Vec::with_capacity(64);

    for i in 0..10 {
        instances.push((format!("mixed_{i}"), gen_mixed_int_continuous(&mut rng, i)));
    }
    for i in 0..10 {
        instances.push((format!("free_wide_{i}"), gen_free_and_wide(&mut rng, i)));
    }
    for i in 0..10 {
        instances.push((
            format!("flow_outflow_{i}"),
            gen_shifted_flow_outflow_clean(&mut rng, i),
        ));
    }
    for i in 0..10 {
        instances.push((
            format!("parallel_cancel_{i}"),
            gen_parallel_substitution_zero_cancel(&mut rng, i),
        ));
    }
    for i in 0..12 {
        instances.push((
            format!("multilevel_tie_{i}"),
            gen_multilevel_and_tie(&mut rng, i),
        ));
    }
    for i in 0..12 {
        instances.push((format!("symmetric_{i}"), gen_symmetric_model(&mut rng, i)));
    }

    assert_eq!(instances.len(), 64);

    let mut stats = CoverageStats::default();
    for (idx, (label, prob)) in instances.iter().enumerate() {
        let seed = rng.next_u64() ^ u64::try_from(idx).unwrap_or(0);
        assert_differential_agreement(label, prob, seed, &mut stats);
    }
    assert!(stats.optimal > 0);
    assert!(stats.infeasible >= 3);
    assert!(stats.unbounded > 0);
    assert!(stats.bare_nodes > 0);
    assert!(stats.max_w1_nodes > 0);
    assert!(stats.max_w4_nodes > 0);
    assert!(stats.cuts_generated > 0);
    assert!(stats.cuts_applied > 0);
    assert!(stats.detection_ticks > 0);
    assert!(stats.presolve_ticks > 0);
}

fn gen_compact_block_assign_part(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    let blocks = rng.range_usize(4, 6);
    let tasks = rng.range_usize(2, 3);
    let resources = rng.range_usize(3, 4);
    let with_setup = idx.is_multiple_of(2);
    let levels = 3 + (idx % 3); // 3..=5 levels

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::new();
    let mut tag = 0_u32;

    let mut block_x: Vec<Vec<Vec<column::Id>>> = Vec::with_capacity(blocks);
    let mut block_y: Vec<Vec<column::Id>> = Vec::with_capacity(blocks);
    let mut planted: Vec<Vec<usize>> = Vec::with_capacity(blocks);

    for _b in 0..blocks {
        let mut t_cols = Vec::with_capacity(tasks);
        let mut ref_r = Vec::with_capacity(tasks);
        let mut used = vec![0_i64; resources];
        let mut weights = Vec::with_capacity(tasks);

        for _i in 0..tasks {
            let mut r_cols = Vec::with_capacity(resources);
            let mut r_w = Vec::with_capacity(resources);
            for _j in 0..resources {
                let col = column::Column::binary().unwrap();
                col_defs.push(col);
                r_cols.push(mb.add_column(col).unwrap());
                r_w.push(rng.range_i64(3, 11));
            }
            let chosen = rng.range_usize(0, resources - 1);
            if let Some(u) = used.get_mut(chosen) {
                *u += r_w.get(chosen).copied().unwrap_or(3);
            }
            ref_r.push(chosen);
            t_cols.push(r_cols);
            weights.push(r_w);
        }

        for r_cols in &t_cols {
            let terms: Vec<(column::Id, i64)> = r_cols.iter().map(|&c| (c, 1)).collect();
            if add_reachable_row(&mut mb, terms, domain::Range::Equal(1), tag) {
                tag += 1;
            }
        }
        for j in 0..resources {
            let mut cap_terms = Vec::with_capacity(tasks);
            for i in 0..tasks {
                if let (Some(cid), Some(wt)) = (
                    t_cols.get(i).and_then(|v| v.get(j)).copied(),
                    weights.get(i).and_then(|v| v.get(j)).copied(),
                ) {
                    cap_terms.push((cid, wt));
                }
            }
            let cap = used.get(j).copied().unwrap_or(0).max(3) + rng.range_i64(0, 2);
            if add_reachable_row(&mut mb, cap_terms, domain::Range::AtMost(cap), tag) {
                tag += 1;
            }
        }

        let mut setup_cols = Vec::new();
        if with_setup {
            for j in 0..resources {
                let col = column::Column::binary().unwrap();
                col_defs.push(col);
                let y = mb.add_column(col).unwrap();
                setup_cols.push(y);
                for row_cols in &t_cols {
                    if let Some(&x) = row_cols.get(j)
                        && add_reachable_row(
                            &mut mb,
                            vec![(x, 1), (y, -1)],
                            domain::Range::AtMost(0),
                            tag,
                        )
                    {
                        tag += 1;
                    }
                }
            }
        }

        block_x.push(t_cols);
        block_y.push(setup_cols);
        planted.push(ref_r);
    }

    if idx % 2 == 1 && blocks >= 2 {
        // Weak coupling across block 0 and block 1 satisfied by planted assignment.
        let mut terms = Vec::new();
        let mut rhs = 0_i64;
        for b in 0..2 {
            if let (Some(bx), Some(pr)) = (block_x.get(b), planted.get(b)) {
                for i in 0..tasks {
                    let j = i % resources;
                    if let Some(&c) = bx.get(i).and_then(|v| v.get(j)) {
                        terms.push((c, 2));
                        if pr.get(i).copied() == Some(j) {
                            rhs += 2;
                        }
                    }
                }
            }
        }
        if add_reachable_row(&mut mb, terms, domain::Range::AtMost(rhs + 1), tag) {
            let _ = tag;
        }
    }

    for lvl_slot in 0..levels {
        let mut obj_terms = Vec::new();
        for (b, bx) in block_x.iter().enumerate() {
            for (i, row_cols) in bx.iter().enumerate() {
                for (j, &cid) in row_cols.iter().enumerate() {
                    let w = match lvl_slot {
                        0 => i64::try_from(((b * 3 + i * 5 + j * 7) % 3) + 1).unwrap_or(1),
                        _ => rng.range_i64(1, 13),
                    };
                    obj_terms.push((cid, w));
                }
            }
            if let Some(by) = block_y.get(b) {
                for &yid in by {
                    let w = if lvl_slot == 0 {
                        3
                    } else {
                        rng.range_i64(1, 7)
                    };
                    obj_terms.push((yid, w));
                }
            }
        }
        let is_last = lvl_slot + 1 == levels;
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            obj_terms,
            LevelSpec {
                offset: 0,
                rule: level::Rule::Exact,
                pos: if is_last {
                    level::Position::Last
                } else {
                    level::Position::Earlier
                },
                attach_hold_row: !is_last && lvl_slot.is_multiple_of(2),
                level_slot: u32::try_from(lvl_slot).unwrap_or(0),
            },
        );
    }

    // Break residual ties cleanly across all integer columns on coordinate 0/1.
    let coord0 = tie::Coordinate::new(0);
    for (pos, cid) in block_x
        .iter()
        .flatten()
        .flatten()
        .chain(block_y.iter().flatten())
        .enumerate()
    {
        let scale = i64::try_from((pos % 7) + 1).unwrap_or(1);
        let sign = if pos.is_multiple_of(2) { scale } else { -scale };
        mb.tie(tie::Entry::new(coord0, *cid, sign)).unwrap();
    }

    Arc::new(mb.build())
}

fn gen_compact_fac_cap_minmax(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    let sites = rng.range_usize(5, 7);
    let customers = rng.range_usize(12, 18);
    let degree = rng.range_usize(3, 4);
    let capacitated = idx.is_multiple_of(2);
    let cont_flow = idx % 3 == 1;

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::new();
    let mut tag = 0_u32;

    let mut open_vars = Vec::with_capacity(sites);
    for _ in 0..sites {
        let col = column::Column::binary().unwrap();
        col_defs.push(col);
        open_vars.push(mb.add_column(col).unwrap());
    }

    let k_max = (sites / 2).max(2);
    let mut site_perm: Vec<usize> = (0..sites).collect();
    for i in (1..site_perm.len()).rev() {
        let j = rng.range_usize(0, i);
        site_perm.swap(i, j);
    }
    let open_list: Vec<usize> = site_perm.iter().take(k_max).copied().collect();

    let card_terms: Vec<(column::Id, i64)> = open_vars.iter().map(|&u| (u, 1)).collect();
    if add_reachable_row(
        &mut mb,
        card_terms,
        domain::Range::AtMost(i64::try_from(k_max).unwrap_or(2)),
        tag,
    ) {
        tag += 1;
    }

    let flow_kind = if cont_flow {
        column::Integrality::Continuous
    } else {
        column::Integrality::Integer
    };
    let z_def = column::Column::bounded(0, 500, flow_kind).unwrap();
    col_defs.push(z_def);
    let z_col = mb.add_column(z_def).unwrap();

    let mut site_demands = vec![0_i64; sites];
    let mut site_arcs: Vec<Vec<(column::Id, i64)>> = vec![Vec::new(); sites];
    let mut routing_terms = Vec::new();

    for i in 0..customers {
        let demand = rng.range_i64(2, 6);
        let home_site = open_list.get(i % open_list.len()).copied().unwrap_or(0);
        if let Some(d_slot) = site_demands.get_mut(home_site) {
            *d_slot += demand;
        }
        let mut nbrs = BTreeSet::new();
        nbrs.insert(home_site);
        while nbrs.len() < degree.min(sites) {
            nbrs.insert(rng.range_usize(0, sites - 1));
        }

        let mut assign_terms = Vec::with_capacity(nbrs.len());
        let mut epi_terms = Vec::with_capacity(nbrs.len() + 1);
        epi_terms.push((z_col, 1));
        for site_idx in nbrs {
            let x_def = column::Column::bounded(0, 1, flow_kind).unwrap();
            col_defs.push(x_def);
            let x = mb.add_column(x_def).unwrap();
            let cost = rng.range_i64(5, 45);
            assign_terms.push((x, 1));
            epi_terms.push((x, -cost));
            routing_terms.push((x, cost));
            if let Some(&u) = open_vars.get(site_idx)
                && add_reachable_row(
                    &mut mb,
                    vec![(x, 1), (u, -1)],
                    domain::Range::AtMost(0),
                    tag,
                )
            {
                tag += 1;
            }
            if let Some(arcs) = site_arcs.get_mut(site_idx) {
                arcs.push((x, demand));
            }
        }
        if add_reachable_row(&mut mb, assign_terms, domain::Range::Equal(1), tag) {
            tag += 1;
        }
        if add_reachable_row(&mut mb, epi_terms, domain::Range::AtLeast(0), tag) {
            tag += 1;
        }
    }

    if capacitated {
        for (site_idx, arcs) in site_arcs.into_iter().enumerate() {
            if arcs.is_empty() {
                continue;
            }
            let Some(&u) = open_vars.get(site_idx) else {
                continue;
            };
            let min_cap = site_demands.get(site_idx).copied().unwrap_or(0);
            let total_possible: i64 = arcs.iter().map(|(_, d)| *d).sum();
            let cap = (min_cap + rng.range_i64(1, 6))
                .max(6)
                .min(total_possible.max(6));
            let mut cap_terms = arcs;
            cap_terms.push((u, -cap));
            if add_reachable_row(&mut mb, cap_terms, domain::Range::AtMost(0), tag) {
                tag += 1;
            }
        }
    }

    let open_cost: Vec<(column::Id, i64)> = open_vars
        .iter()
        .enumerate()
        .map(|(j, &u)| {
            (
                u,
                15 + i64::try_from(j * 3).unwrap_or(0) + rng.range_i64(1, 10),
            )
        })
        .collect();
    push_level_with_optional_row(
        &mut mb,
        &col_defs,
        open_cost,
        LevelSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Earlier,
            attach_hold_row: true,
            level_slot: 0,
        },
    );
    push_level_with_optional_row(
        &mut mb,
        &col_defs,
        vec![(z_col, 1)],
        LevelSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Earlier,
            attach_hold_row: false,
            level_slot: 1,
        },
    );
    push_level_with_optional_row(
        &mut mb,
        &col_defs,
        routing_terms,
        LevelSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Last,
            attach_hold_row: false,
            level_slot: 2,
        },
    );

    Arc::new(mb.build())
}

fn gen_compact_sparse_bundle_setpack(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    let vars = rng.range_usize(48, 84);
    let levels = if idx.is_multiple_of(2) { 2 } else { 3 };

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::with_capacity(vars);
    let mut cols = Vec::with_capacity(vars);
    for _ in 0..vars {
        let col = column::Column::binary().unwrap();
        col_defs.push(col);
        cols.push(mb.add_column(col).unwrap());
    }

    let mut planted = vec![false; vars];
    let mut ones = Vec::new();
    let mut zeros = Vec::new();
    for (pos, flag) in planted.iter_mut().enumerate() {
        if rng.coin(3, 10) {
            *flag = true;
            ones.push(pos);
        } else {
            zeros.push(pos);
        }
    }
    if ones.is_empty() {
        if let Some(f) = planted.first_mut() {
            *f = true;
        }
        ones.push(0);
    }

    let mut tag = 0_u32;
    let num_cliques = vars / 2;
    for r in 0..num_cliques {
        let sz = rng.range_usize(3, 6);
        let mut chosen = BTreeSet::new();
        if rng.coin(1, 2)
            && let Some(&one_idx) = ones.get((r * 5) % ones.len())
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
                .filter_map(|p| cols.get(p).map(|&c| (c, 1)))
                .collect();
            if add_reachable_row(&mut mb, terms, domain::Range::AtMost(1), tag) {
                tag += 1;
            }
        }
    }

    for _ in 0..6 {
        let sz = rng.range_usize(6, 12);
        let mut used = BTreeSet::new();
        while used.len() < sz {
            used.insert(rng.range_usize(0, vars - 1));
        }
        let mut terms = Vec::with_capacity(used.len());
        let mut rhs = 0_i64;
        for pos in used {
            let w = rng.range_i64(2, 9);
            if let Some(&cid) = cols.get(pos) {
                terms.push((cid, w));
                if planted.get(pos).copied() == Some(true) {
                    rhs += w;
                }
            }
        }
        if add_reachable_row(
            &mut mb,
            terms,
            domain::Range::AtMost(rhs + rng.range_i64(0, 3)),
            tag,
        ) {
            tag += 1;
        }
    }

    for r in 0..10 {
        let sz = rng.range_usize(4, 8);
        let mut chosen = BTreeSet::new();
        if let Some(&one_idx) = ones.get((r * 3 + 1) % ones.len()) {
            chosen.insert(one_idx);
        }
        while chosen.len() < sz {
            chosen.insert(rng.range_usize(0, vars - 1));
        }
        let mut terms = Vec::with_capacity(chosen.len());
        let mut rhs_max = 0_i64;
        for pos in chosen {
            let a = rng.range_i64(1, 3);
            if let Some(&cid) = cols.get(pos) {
                terms.push((cid, a));
                if planted.get(pos).copied() == Some(true) {
                    rhs_max += a;
                }
            }
        }
        if add_reachable_row(
            &mut mb,
            terms,
            domain::Range::AtLeast(rhs_max.clamp(1, 2)),
            tag,
        ) {
            tag += 1;
        }
    }

    // Level 0: zero cost on ~80% of columns, non-zero weights on sparse core.
    let mut lvl0_terms = Vec::new();
    for (pos, &cid) in cols.iter().enumerate() {
        if pos < 8 || rng.coin(1, 5) {
            let w = rng.range_i64(-7, 7);
            if w != 0 {
                lvl0_terms.push((cid, w));
            }
        }
    }
    if lvl0_terms.is_empty() {
        lvl0_terms.push((*cols.first().unwrap(), -3));
    }
    push_level_with_optional_row(
        &mut mb,
        &col_defs,
        lvl0_terms,
        LevelSpec {
            offset: 0,
            rule: level::Rule::Exact,
            pos: level::Position::Earlier,
            attach_hold_row: true,
            level_slot: 0,
        },
    );

    for lvl_slot in 1..levels {
        let mut terms = Vec::with_capacity(vars);
        for &cid in &cols {
            let w = rng.range_i64(-11, 11);
            if w != 0 {
                terms.push((cid, w));
            }
        }
        let is_last = lvl_slot + 1 == levels;
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            terms,
            LevelSpec {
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

    let coord0 = tie::Coordinate::new(0);
    for (pos, &cid) in cols.iter().enumerate() {
        let scale = i64::try_from((pos % 9) + 1).unwrap_or(1);
        let sign = if pos.is_multiple_of(2) { scale } else { -scale };
        mb.tie(tie::Entry::new(coord0, cid, sign)).unwrap();
    }

    Arc::new(mb.build())
}

fn gen_compact_multi_knap_fixed(rng: &mut SplitMix64, idx: usize) -> Arc<problem::MipProblem> {
    let use_indicators = idx.is_multiple_of(2);
    let items = if use_indicators {
        rng.range_usize(15, 24)
    } else {
        rng.range_usize(22, 34)
    };
    let levels = 2 + (idx % 3); // 2..=4 levels

    let mut mb = builder::Builder::new();
    let mut col_defs = Vec::new();
    let mut tag = 0_u32;

    let mut x_cols = Vec::with_capacity(items);
    let mut y_cols = Vec::with_capacity(items);
    let mut planted_x = Vec::with_capacity(items);
    let mut planted_y = Vec::with_capacity(items);

    for k in 0..items {
        let cap_u = rng.range_i64(4, 10);
        // Keep integer activity when tolerances + TieOrder pin unique optimal face, or mix
        // continuous on Exact-only variants.
        let kind = if k.is_multiple_of(3) && idx.is_multiple_of(3) {
            column::Integrality::Continuous
        } else {
            column::Integrality::Integer
        };
        let x_def = column::Column::bounded(0, cap_u, kind).unwrap();
        let y_def = column::Column::binary().unwrap();
        col_defs.push(x_def);
        let x = mb.add_column(x_def).unwrap();
        col_defs.push(y_def);
        let y = mb.add_column(y_def).unwrap();

        let active = rng.coin(1, 2);
        let px = if active { rng.range_i64(1, cap_u) } else { 0 };
        let py = i64::from(active);

        if use_indicators {
            col_defs.push(y_def);
            let y_off = mb.add_column(y_def).unwrap();
            let _ = add_reachable_row(
                &mut mb,
                vec![(y, 1), (y_off, 1)],
                domain::Range::Equal(1),
                tag,
            );
            tag += 1;
            let ind_row = mb
                .row_domain(
                    vec![(x, 1), (y_off, cap_u)],
                    domain::Range::AtMost(cap_u),
                    row::Origin::Model(row::Tag::new(tag)),
                )
                .unwrap();
            tag += 1;
            mb.indicator(y_off, x, ind_row).unwrap();
        } else {
            let _ = add_reachable_row(
                &mut mb,
                vec![(x, 1), (y, -cap_u)],
                domain::Range::AtMost(0),
                tag,
            );
            tag += 1;
        }

        x_cols.push(x);
        y_cols.push(y);
        planted_x.push(px);
        planted_y.push(py);
    }

    for _ in 0..4 {
        let mut terms = Vec::new();
        let mut used = 0_i64;
        for k in 0..items {
            if !rng.coin(1, 2) {
                continue;
            }
            let wx = rng.range_i64(1, 4);
            let sy = rng.range_i64(2, 7);
            if let (Some(&xk), Some(&yk)) = (x_cols.get(k), y_cols.get(k)) {
                terms.push((xk, wx));
                terms.push((yk, sy));
                used += wx * planted_x.get(k).copied().unwrap_or(0)
                    + sy * planted_y.get(k).copied().unwrap_or(0);
            }
        }
        if !terms.is_empty()
            && add_reachable_row(
                &mut mb,
                terms,
                domain::Range::AtMost(used + rng.range_i64(1, 6)),
                tag,
            )
        {
            tag += 1;
        }
    }

    for g in 0..3 {
        let mut terms = Vec::new();
        let mut used = 0_i64;
        for k in (g..items).step_by(3) {
            if let Some(&xk) = x_cols.get(k) {
                terms.push((xk, 1));
                used += planted_x.get(k).copied().unwrap_or(0);
            }
        }
        if !terms.is_empty()
            && used > 0
            && add_reachable_row(
                &mut mb,
                terms,
                domain::Range::AtLeast((used * 2 / 3).max(1)),
                tag,
            )
        {
            tag += 1;
        }
    }

    for lvl_slot in 0..levels {
        let mut terms = Vec::new();
        for k in 0..items {
            let Some(&xk) = x_cols.get(k) else {
                continue;
            };
            let Some(&yk) = y_cols.get(k) else {
                continue;
            };
            terms.push((yk, rng.range_i64(-6, 9)));
            terms.push((xk, rng.range_i64(-5, 5)));
        }
        terms.retain(|&(_, c)| c != 0);
        if terms.is_empty() {
            terms.push((*y_cols.first().unwrap(), 1));
        }
        let is_last = lvl_slot + 1 == levels;
        let rule = if is_last || idx.is_multiple_of(3) {
            level::Rule::Exact
        } else if (idx + lvl_slot).is_multiple_of(2) {
            level::Rule::Tolerance {
                numerator: 1,
                denominator: 10,
            }
        } else {
            level::Rule::AbsoluteRatio {
                numerator: 3,
                denominator: 2,
            }
        };
        push_level_with_optional_row(
            &mut mb,
            &col_defs,
            terms,
            LevelSpec {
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
    }

    Arc::new(mb.build())
}

fn hold_upper_limit(rule: level::Rule, val: &number::Rational) -> number::Rational {
    match rule {
        level::Rule::Exact => val.clone(),
        level::Rule::Absolute { amount } => val.clone() + number::Rational::from(amount),
        level::Rule::AbsoluteRatio {
            numerator,
            denominator,
        } => {
            val.clone()
                + number::Rational::new(numerator, denominator)
                    .unwrap_or_else(|_| number::Rational::zero())
        }
        level::Rule::Tolerance {
            numerator,
            denominator,
        } => {
            if numerator == 0 || val.is_zero() {
                return val.clone();
            }
            let ratio = number::Rational::new(i128::from(numerator), i128::from(denominator))
                .unwrap_or_else(|_| number::Rational::zero());
            let abs_val = if *val < number::Rational::zero() {
                -val.clone()
            } else {
                val.clone()
            };
            val.clone() + abs_val * ratio
        }
    }
}

fn assert_multilevel_agreement(
    label: &str,
    prob: &Arc<problem::MipProblem>,
    seed: u64,
    stats: &mut CoverageStats,
) {
    let all_exact = prob
        .objectives()
        .levels()
        .all(|(_, lvl)| lvl.rule() == level::Rule::Exact);
    if all_exact {
        assert_differential_agreement(label, prob, seed, stats);
        return;
    }

    let bare_cfg = bare_reference_config().with_seed(seed);
    let max_w1_cfg = maximal_config(1, seed);
    let max_w4_cfg = maximal_config(4, seed);

    let bare_out = solve::solve(Arc::clone(prob), &bare_cfg).unwrap();
    let w1_a = solve::solve(Arc::clone(prob), &max_w1_cfg).unwrap();
    let w1_b = solve::solve(Arc::clone(prob), &max_w1_cfg).unwrap();
    let w4_a = solve::solve(Arc::clone(prob), &max_w4_cfg).unwrap();
    let w4_b = solve::solve(Arc::clone(prob), &max_w4_cfg).unwrap();

    verify_outcome(label, "bare", prob, &bare_out);
    verify_outcome(label, "max-w1-a", prob, &w1_a);
    verify_outcome(label, "max-w1-b", prob, &w1_b);
    verify_outcome(label, "max-w4-a", prob, &w4_a);
    verify_outcome(label, "max-w4-b", prob, &w4_b);

    let s_bare = summarize(&bare_out);
    let s_w1_a = summarize(&w1_a);
    let s_w1_b = summarize(&w1_b);
    let s_w4_a = summarize(&w4_a);
    let s_w4_b = summarize(&w4_b);

    assert_eq!(
        s_w1_a, s_w1_b,
        "{label}: workers=1 repeatability failed across identical runs"
    );
    assert_eq!(
        s_w4_a, s_w4_b,
        "{label}: workers=4 repeatability failed across identical runs"
    );
    assert_eq!(
        s_bare.verdict, s_w1_a.verdict,
        "{label}: bare vs w1 verdict"
    );
    assert_eq!(s_w1_a.verdict, s_w4_a.verdict, "{label}: w1 vs w4 verdict");
    assert_eq!(
        s_bare.dual_bounds, s_w1_a.dual_bounds,
        "{label}: bare vs max-w1 dual_bounds mismatch"
    );
    assert_eq!(
        s_w1_a.dual_bounds, s_w4_a.dual_bounds,
        "{label}: max-w1 vs max-w4 dual_bounds mismatch"
    );
    assert_eq!(
        s_bare.level_values.last(),
        s_w1_a.level_values.last(),
        "{label}: bare vs max-w1 final level value mismatch"
    );
    assert_eq!(
        s_w1_a.level_values.last(),
        s_w4_a.level_values.last(),
        "{label}: max-w1 vs max-w4 final level value mismatch"
    );

    // Every earlier held level must lie inside `[dual_bound, hold_upper_limit(dual_bound)]`.
    for (mode, sum) in [("bare", &s_bare), ("w1", &s_w1_a), ("w4", &s_w4_a)] {
        for (slot, (_, lvl)) in prob.objectives().levels().enumerate() {
            let Some(val) = sum.level_values.get(slot) else {
                continue;
            };
            let Some(bnd) = sum.dual_bounds.get(slot).and_then(Option::as_ref) else {
                continue;
            };
            assert!(
                val >= bnd,
                "{label} [{mode}] level {slot} value {val} < dual bound {bnd}"
            );
            if lvl.position() == level::Position::Earlier {
                let lim = hold_upper_limit(lvl.rule(), bnd);
                assert!(
                    val <= &lim,
                    "{label} [{mode}] level {slot} value {val} > hold limit {lim}"
                );
            }
        }
    }

    match s_bare.verdict {
        solve::LevelVerdict::Optimal => stats.optimal += 1,
        solve::LevelVerdict::Infeasible => stats.infeasible += 1,
        solve::LevelVerdict::Unbounded => stats.unbounded += 1,
        _ => {}
    }
    stats.bare_nodes += s_bare.nodes_processed;
    stats.max_w1_nodes += s_w1_a.nodes_processed;
    stats.max_w4_nodes += s_w4_a.nodes_processed;
    stats.cuts_generated += s_w1_a.cuts_generated;
    stats.cuts_applied += s_w1_a.cuts_applied;
    stats.detection_ticks += w1_a
        .metrics
        .work
        .global_clock
        .stats()
        .get(clock::CounterFamily::Detection);
    stats.presolve_ticks += w1_a.metrics.phase_raw(metrics::Phase::Presolve);
}

#[test]
fn bare_vs_maximal_multilevel_or_families_differential_oracle() {
    let mut rng = SplitMix64::new(SUITE_SEED ^ 0x4242_1357_9bdf_2468);
    let mut instances: Vec<(String, Arc<problem::MipProblem>)> = Vec::with_capacity(16);

    for i in 0..4 {
        instances.push((
            format!("block_assign_part_{i}"),
            gen_compact_block_assign_part(&mut rng, i),
        ));
    }
    for i in 0..4 {
        instances.push((
            format!("fac_cap_minmax_{i}"),
            gen_compact_fac_cap_minmax(&mut rng, i),
        ));
    }
    for i in 0..4 {
        instances.push((
            format!("sparse_bundle_setpack_{i}"),
            gen_compact_sparse_bundle_setpack(&mut rng, i),
        ));
    }
    for i in 0..4 {
        instances.push((
            format!("multi_knap_fixed_{i}"),
            gen_compact_multi_knap_fixed(&mut rng, i),
        ));
    }

    assert_eq!(instances.len(), 16);
    for (label, prob) in &instances {
        let ncols = prob.columns().len();
        let nlevels = prob.objectives().levels().count();
        assert!(
            (40..=120).contains(&ncols),
            "{label} has {ncols} cols outside 40..=120"
        );
        assert!(
            (2..=5).contains(&nlevels),
            "{label} has {nlevels} levels outside 2..=5"
        );
    }

    let mut stats = CoverageStats::default();
    for (idx, (label, prob)) in instances.iter().enumerate() {
        let seed = rng.next_u64() ^ u64::try_from(idx).unwrap_or(0);
        assert_multilevel_agreement(label, prob, seed, &mut stats);
    }

    assert_eq!(stats.optimal, 16);
    assert!(stats.bare_nodes > 0 || stats.max_w1_nodes > 0);
    assert!(stats.cuts_generated > 0);
    assert!(stats.presolve_ticks > 0);
}
