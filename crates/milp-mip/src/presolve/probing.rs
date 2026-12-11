//! Generalized binary & indicator switch probing eliminating arbitrary candidate cliffs.
//!
//! Ranks all unfixed binary candidates deterministically across native indicator
//! triggers, cardinality switches, clique hubs, and high-impact linear rows without
//! arbitrary fanout or row-length cutoffs. Meters smoothly with [`clock::DetClock`], harvests common
//! feasible tightenings and binary equivalences across both branches, and triggers
//! generalized `O(k log k)` cardinality covering refutations (`K >= 1`).
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem, space};

use super::{cover, disjunctive, record, working};
use crate::kernel;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ProbeCandidateKey {
    ind_impact_inv: usize,
    total_impact_inv: usize,
    card_count_inv: usize,
    col_slot: u32,
}

/// Runs generalized ranked probing + cardinality covering refutations over `ws`.
///
/// Returns `Ok(true)` if any fixing, tightening, binary equivalence, or refutation occurred.
pub fn run(
    ws: &mut working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }

    let mut engine = disjunctive::SparseBranchEngine::new(ws, clock);

    // Rank all unfixed binary columns deterministically, partitioning explicit indicator
    // triggers (`ind_impact > 0`) before general high-impact candidates so conditional
    // mode switches trigger refutations before large global cover enumeration.
    let (ind_triggers, rest_candidates) = rank_binary_probe_candidates(ws);
    let root_val = kernel::structure::global_validity();
    let eff_nnz = effective_probing_nnz(ws.total_live_nnz());
    let probe_yield_base = eff_nnz.saturating_mul(1_536).max(4_194_304);
    let slice_cap_sub = eff_nnz.saturating_mul(3_072).max(8_388_608);
    let cond_cover_base = eff_nnz.saturating_mul(2_048).max(8_388_608);
    let mut loop_state = ProbeLoopState {
        cond_cover_base,
        cond_cover_rem: cond_cover_base,
        cond_cover_fruitless_streak: 0,
        progress: false,
    };
    let slice_opts = ProbeLoopOpts {
        acceptance,
        root_val,
        probe_yield_base,
        cancel,
    };

    if !ind_triggers.is_empty() {
        let mut slice_frame = clock.push_frame_sub_ticks(slice_cap_sub);
        probe_candidate_slice(
            ws,
            &mut engine,
            implications,
            &ind_triggers,
            slice_opts,
            &mut loop_state,
            slice_frame.clock_mut(),
        )?;
    }
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(loop_state.progress);
    }

    // Generalized conditional cardinality covering refutations (sum y_s <= K, K >= 1).
    let groups = cover::extract_covering_groups(ws);
    if !groups.is_empty() {
        let mut fruitless_chunks = 0_usize;
        let mut any_cover_progress = false;
        {
            let mut cover_frame = clock.push_frame_sub_ticks(slice_cap_sub);
            let c_clk = cover_frame.clock_mut();
            for chunk in groups.chunks(16) {
                if clock::CancelToken::any_cancelled(cancel) || c_clk.is_frame_expired() {
                    break;
                }
                let chunk_progress = cover::run_cardinality_covering_refutations(
                    ws,
                    &mut engine,
                    implications,
                    chunk,
                    cancel,
                    c_clk,
                )?;
                if chunk_progress {
                    any_cover_progress = true;
                    fruitless_chunks = 0;
                } else {
                    fruitless_chunks = fruitless_chunks.saturating_add(1);
                    if fruitless_chunks >= 3 {
                        break;
                    }
                }
            }
        }
        if any_cover_progress {
            loop_state.progress = true;
            if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                return Ok(loop_state.progress);
            }
            engine.refresh_base(ws, clock);
        }
    }
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(loop_state.progress);
    }

    if !rest_candidates.is_empty() {
        let mut slice_frame = clock.push_frame_sub_ticks(slice_cap_sub);
        probe_candidate_slice(
            ws,
            &mut engine,
            implications,
            &rest_candidates,
            slice_opts,
            &mut loop_state,
            slice_frame.clock_mut(),
        )?;
    }

    Ok(loop_state.progress)
}

#[derive(Clone, Copy)]
struct ProbeLoopOpts<'a> {
    acceptance: space::Acceptance,
    root_val: milp_core::space::validity::Validity,
    probe_yield_base: u64,
    cancel: Option<&'a clock::CancelToken>,
}

struct ProbeLoopState {
    cond_cover_base: u64,
    cond_cover_rem: u64,
    cond_cover_fruitless_streak: u32,
    progress: bool,
}

fn integer_sqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut lo = 1_u64;
    let mut hi = n.min(1_u64 << 32);
    while lo < hi {
        let mid = lo.saturating_add(hi.saturating_sub(lo).saturating_add(1) / 2);
        if mid.saturating_mul(mid) <= n {
            lo = mid;
        } else {
            hi = mid.saturating_sub(1);
        }
    }

    lo
}

fn effective_probing_nnz(live_nnz: usize) -> u64 {
    const SATURATION_NNZ: u64 = 24_576;
    const SUBLINEAR_SLOPE: u64 = 64;

    let nnz = u64::try_from(live_nnz.max(1)).unwrap_or(1);
    if nnz <= SATURATION_NNZ {
        return nnz;
    }
    let tail = integer_sqrt(nnz).saturating_sub(integer_sqrt(SATURATION_NNZ));

    SATURATION_NNZ.saturating_add(tail.saturating_mul(SUBLINEAR_SLOPE))
}

fn probe_candidate_slice(
    ws: &mut working::Working,
    engine: &mut disjunctive::SparseBranchEngine,
    implications: &mut kernel::structure::ImplicationTable,
    candidates: &[u32],
    opts: ProbeLoopOpts<'_>,
    state: &mut ProbeLoopState,
    clock: &mut clock::DetClock,
) -> Result<(), record::Contradiction> {
    let cancel = opts.cancel;
    let mut last_yield_sub = clock.spent_sub_ticks();
    let mut probes_since_yield = 0_u64;

    for &col_slot in candidates {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(());
        }
        if probes_since_yield >= 16
            && clock.spent_sub_ticks().saturating_sub(last_yield_sub) >= opts.probe_yield_base
        {
            break;
        }
        if !ws.is_binary(col_slot) {
            continue;
        }
        ws.counts.columns_probed = ws.counts.columns_probed.saturating_add(1);
        probes_since_yield = probes_since_yield.saturating_add(1);

        let mut out_0 = engine.probe_branch(ws, implications, col_slot, 0, cancel, clock);
        maybe_refute_branch(
            &mut RefuteEnv {
                ws,
                engine,
                implications,
                cancel,
                clock,
            },
            (col_slot, 0),
            &mut out_0,
            state,
        )?;
        let mut out_1 = engine.probe_branch(ws, implications, col_slot, 1, cancel, clock);
        maybe_refute_branch(
            &mut RefuteEnv {
                ws,
                engine,
                implications,
                cancel,
                clock,
            },
            (col_slot, 1),
            &mut out_1,
            state,
        )?;

        match (out_0, out_1) {
            (disjunctive::BranchOutcome::Interrupted, _)
            | (_, disjunctive::BranchOutcome::Interrupted) => return Ok(()),
            (
                disjunctive::BranchOutcome::Infeasible { witness: w0 },
                disjunctive::BranchOutcome::Infeasible { witness: w1 },
            ) => {
                let c = record::Contradiction::ProbeBothInfeasible {
                    column: problem::column::Id::new(col_slot),
                    low_witness: w0,
                    high_witness: w1,
                };
                ws.record_contradiction(c.clone());
                return Err(c);
            }
            (
                disjunctive::BranchOutcome::Infeasible { witness },
                disjunctive::BranchOutcome::Feasible { changes },
            ) => {
                if apply_implied_branch_fixing(ws, col_slot, 1, 0, witness, &changes)? {
                    state.progress = true;
                    probes_since_yield = 0;
                    last_yield_sub = clock.spent_sub_ticks();
                    engine.refresh_base(ws, clock);
                }
            }
            (
                disjunctive::BranchOutcome::Feasible { changes },
                disjunctive::BranchOutcome::Infeasible { witness },
            ) => {
                if apply_implied_branch_fixing(ws, col_slot, 0, 1, witness, &changes)? {
                    state.progress = true;
                    probes_since_yield = 0;
                    last_yield_sub = clock.spent_sub_ticks();
                    engine.refresh_base(ws, clock);
                }
            }
            (
                disjunctive::BranchOutcome::Feasible { changes: c0 },
                disjunctive::BranchOutcome::Feasible { changes: c1 },
            ) => {
                record_feasible_probe(ws, implications, col_slot, 0, &c0, opts.root_val);
                record_feasible_probe(ws, implications, col_slot, 1, &c1, opts.root_val);
                let harvested = harvest_common_and_equiv(ws, col_slot, &c0, &c1, opts.acceptance)?;
                if harvested {
                    state.progress = true;
                    probes_since_yield = 0;
                    last_yield_sub = clock.spent_sub_ticks();
                    engine.refresh_base(ws, clock);
                }
            }
        }
    }

    Ok(())
}

struct RefuteEnv<'a> {
    ws: &'a working::Working,
    engine: &'a mut disjunctive::SparseBranchEngine,
    implications: &'a kernel::structure::ImplicationTable,
    cancel: Option<&'a clock::CancelToken>,
    clock: &'a mut clock::DetClock,
}

fn maybe_refute_branch(
    env: &mut RefuteEnv<'_>,
    (col_slot, probe_val): (u32, i64),
    outcome: &mut disjunctive::BranchOutcome,
    state: &mut ProbeLoopState,
) -> Result<(), record::Contradiction> {
    let disjunctive::BranchOutcome::Feasible { ref changes } = *outcome else {
        return Ok(());
    };
    if state.cond_cover_rem == 0
        || !changes
            .iter()
            .any(|ch| ch.col != col_slot && ch.lower == ch.upper)
    {
        return Ok(());
    }
    let before = env.clock.spent_sub_ticks();
    let witness = {
        let mut ref_frame = env.clock.push_frame_sub_ticks(state.cond_cover_rem);
        cover::check_conditional_covering_refutation(
            env.ws,
            env.engine,
            env.implications,
            cover::ProbeRefutationContext {
                probe_col: col_slot,
                probe_val,
                changes,
            },
            env.cancel,
            ref_frame.clock_mut(),
        )?
    };
    let spent = env.clock.spent_sub_ticks().saturating_sub(before);
    if let Some(wit) = witness {
        state.cond_cover_fruitless_streak = 0;
        state.cond_cover_rem = state.cond_cover_rem.max(state.cond_cover_base / 2);
        *outcome = disjunctive::BranchOutcome::Infeasible { witness: wit };
    } else {
        state.cond_cover_rem = state.cond_cover_rem.saturating_sub(spent);
        state.cond_cover_fruitless_streak = state.cond_cover_fruitless_streak.saturating_add(1);
        if state.cond_cover_fruitless_streak >= 3 {
            state.cond_cover_rem /= 2;
        }
    }

    Ok(())
}

fn apply_implied_branch_fixing(
    ws: &mut working::Working,
    col_slot: u32,
    fixed_val: i64,
    infeasible_val: i64,
    witness: Option<problem::constraint::Id>,
    changes: &[disjunctive::BranchChange],
) -> Result<bool, record::Contradiction> {
    ws.probe_observations.push(record::ProbeObservation {
        column: col_slot,
        value: infeasible_val,
        verdict: record::ProbeVerdict::Infeasible,
        implied: Vec::new(),
    });
    let mut updated = false;
    match ws.fix_column(col_slot, fixed_val, record::Fixing::Probed, witness) {
        working::BoundUpdate::Infeasible => {
            return Err(ws
                .contradiction
                .clone()
                .unwrap_or(record::Contradiction::Column {
                    column: problem::column::Id::new(col_slot),
                    row: witness,
                }));
        }
        working::BoundUpdate::Updated => {
            ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
            updated = true;
        }
        working::BoundUpdate::Unchanged => {}
    }
    for ch in changes {
        if ch.col == col_slot {
            continue;
        }
        for (side, val) in [
            (domain::Side::Lower, ch.lower),
            (domain::Side::Upper, ch.upper),
        ] {
            match ws.tighten_bound(ch.col, side, val, record::Fixing::Probed, witness) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(ch.col),
                            row: witness,
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    updated = true;
                }
                working::BoundUpdate::Unchanged => {}
            }
        }
    }

    Ok(updated)
}

fn rank_binary_probe_candidates(ws: &working::Working) -> (Vec<u32>, Vec<u32>) {
    let mut keyed = Vec::new();
    for slot in 0..ws.boxes.len() {
        let Ok(col_slot) = u32::try_from(slot) else {
            break;
        };
        if !ws.is_binary(col_slot) || ws.eliminated.get(slot).copied().unwrap_or(true) {
            continue;
        }
        let mut ind_impact = 0_usize;
        if let Some(ind_list) = ws.ind_lit_inc.get(slot) {
            for &i_idx in ind_list {
                let Some(ind) = ws.indicators.get(i_idx) else {
                    continue;
                };
                if !ind.live {
                    continue;
                }
                let coupled_deg: usize = ind
                    .terms
                    .iter()
                    .map(|&(t_col, _)| {
                        ws.row_inc.get(t_col as usize).map_or(0, |rs| {
                            rs.iter()
                                .filter(|&&r| ws.rows.get(r).is_some_and(|rw| rw.live))
                                .count()
                        })
                    })
                    .sum();
                ind_impact = ind_impact.saturating_add(1).saturating_add(
                    ind.terms
                        .len()
                        .saturating_mul(1usize.saturating_add(coupled_deg)),
                );
            }
        }
        let card_cnt = ws.card_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&k| ws.cardinalities.get(k).is_some_and(|c| c.live))
                .count()
        });
        let row_cnt = ws.row_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&r| ws.rows.get(r).is_some_and(|rw| rw.live))
                .count()
        });
        let pay_cnt = ws.ind_pay_inc.get(slot).map_or(0, |v| {
            v.iter()
                .filter(|&&i| ws.indicators.get(i).is_some_and(|ind| ind.live))
                .count()
        });
        let total_impact = ind_impact
            .saturating_add(card_cnt.saturating_mul(4))
            .saturating_add(row_cnt)
            .saturating_add(pay_cnt.saturating_mul(2));
        if total_impact == 0 {
            continue;
        }

        keyed.push(ProbeCandidateKey {
            ind_impact_inv: usize::MAX.saturating_sub(ind_impact),
            total_impact_inv: usize::MAX.saturating_sub(total_impact),
            card_count_inv: usize::MAX.saturating_sub(card_cnt),
            col_slot,
        });
    }
    keyed.sort_unstable();
    let ind_triggers = keyed
        .iter()
        .filter(|k| k.ind_impact_inv < usize::MAX)
        .map(|k| k.col_slot)
        .collect();
    let rest_candidates = keyed
        .into_iter()
        .filter(|k| k.ind_impact_inv == usize::MAX)
        .map(|k| k.col_slot)
        .collect();

    (ind_triggers, rest_candidates)
}

fn record_feasible_probe(
    ws: &mut working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    col_slot: u32,
    val: i64,
    changes: &[disjunctive::BranchChange],
    validity: milp_core::space::validity::Validity,
) {
    let mut learned = Vec::new();
    let trigger = kernel::trail::Literal::from_indicator(
        problem::column::Id::new(col_slot),
        if val == 1 {
            problem::constraint::ActiveOn::One
        } else {
            problem::constraint::ActiveOn::Zero
        },
    );
    for ch in changes {
        if ch.col == col_slot {
            continue;
        }
        let Some(&orig) = ws.boxes.get(ch.col as usize) else {
            continue;
        };
        let Some(&open) = ws.opens.get(ch.col as usize) else {
            continue;
        };
        if open.lower_open || ch.lower > orig.lower() {
            learned.push((ch.col, domain::Side::Lower, ch.lower));
            implications.insert(kernel::structure::ImplicationEdge {
                trigger,
                implied: kernel::trail::Literal::lower(problem::column::Id::new(ch.col), ch.lower),
                support: None,
                validity,
            });
        }
        if open.upper_open || ch.upper < orig.upper() {
            learned.push((ch.col, domain::Side::Upper, ch.upper));
            implications.insert(kernel::structure::ImplicationEdge {
                trigger,
                implied: kernel::trail::Literal::upper(problem::column::Id::new(ch.col), ch.upper),
                support: None,
                validity,
            });
        }
    }
    if !learned.is_empty() {
        ws.probe_observations.push(record::ProbeObservation {
            column: col_slot,
            value: val,
            verdict: record::ProbeVerdict::Feasible,
            implied: learned,
        });
    }
}

fn harvest_common_and_equiv(
    ws: &mut working::Working,
    probe_col: u32,
    c0: &[disjunctive::BranchChange],
    c1: &[disjunctive::BranchChange],
    acceptance: space::Acceptance,
) -> Result<bool, record::Contradiction> {
    let mut map0: BTreeMap<u32, (i64, i64)> = BTreeMap::new();
    for ch in c0 {
        map0.insert(ch.col, (ch.lower, ch.upper));
    }

    let mut progress = false;
    for ch1 in c1 {
        if ch1.col == probe_col {
            continue;
        }
        let Some(&(lo0, hi0)) = map0.get(&ch1.col) else {
            continue;
        };
        // Common tightening valid in BOTH feasible branches: [min(lo0, lo1), max(hi0, hi1)].
        let common_lo = lo0.min(ch1.lower);
        let common_hi = hi0.max(ch1.upper);

        match ws.tighten_bound(
            ch1.col,
            domain::Side::Lower,
            common_lo,
            record::Fixing::Probed,
            None,
        ) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(ch1.col),
                        row: None,
                    }));
            }
            working::BoundUpdate::Updated => {
                ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                progress = true;
            }
            working::BoundUpdate::Unchanged => {}
        }
        match ws.tighten_bound(
            ch1.col,
            domain::Side::Upper,
            common_hi,
            record::Fixing::Probed,
            None,
        ) {
            working::BoundUpdate::Infeasible => {
                return Err(ws
                    .contradiction
                    .clone()
                    .unwrap_or(record::Contradiction::Column {
                        column: problem::column::Id::new(ch1.col),
                        row: None,
                    }));
            }
            working::BoundUpdate::Updated => {
                ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                progress = true;
            }
            working::BoundUpdate::Unchanged => {}
        }

        // Binary equivalence harvesting (`x_target == probe_col` or `1 - probe_col`).
        if !matches!(acceptance, space::Acceptance::Refusing)
            && ch1.col > probe_col
            && ws.is_binary(ch1.col)
            && ws.col_guards.get(ch1.col as usize).copied() == Some(working::Guard::Open)
            && lo0 == hi0
            && ch1.lower == ch1.upper
            && lo0 != ch1.lower
        {
            let same = lo0 == 0 && ch1.lower == 1;
            let (probe_coeff, rhs_val) = if same {
                (-1_i64, 0_i128)
            } else {
                (1_i64, 1_i128)
            };
            let eq_row = working::WorkingRow {
                terms: vec![(probe_col, probe_coeff), (ch1.col, 1)],
                lower: Some(rhs_val),
                upper: Some(rhs_val),
                live: true,
                guard: working::Guard::Open,
                origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                orig_id: None,
                shadow_of_indicator: None,
            };
            ws.push_linear_row(eq_row);
            ws.records.push(record::Record::BinaryEquivalent {
                target: problem::column::Id::new(ch1.col),
                source: problem::column::Id::new(probe_col),
                relation: if same {
                    record::Relation::Equal
                } else {
                    record::Relation::Complement
                },
            });
            progress = true;
        }
    }

    Ok(progress)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};

    use crate::policy;
    use crate::presolve::{self, record};

    fn build_conditional_cover_problem(
        items: usize,
        groups: usize,
        k_cap: usize,
        perm_mode: usize,
    ) -> problem::Problem {
        let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
        for g in 0..groups {
            let mut covered = Vec::new();
            for p in 0..items {
                let miss_a = (g.saturating_mul(3).saturating_add(1)) % items;
                let miss_b = (g.saturating_mul(5).saturating_add(7)) % items;
                let is_planted = g < k_cap;
                let skip = if is_planted {
                    p % k_cap != g && (p == miss_a || p == miss_b)
                } else {
                    p == miss_a || p == miss_b
                };
                if !skip {
                    covered.push(p);
                }
            }
            group_covers.push(covered);
        }

        // Total columns: u_0..u_G, v, v_off, excess, t_max, plus all x_{g,p}.
        let mut x_specs = Vec::new();
        for (g, cov) in group_covers.iter().enumerate() {
            for &p in cov {
                x_specs.push((g, p));
            }
        }
        let n_base = groups + 4;
        let total = n_base + x_specs.len();
        let mut order: Vec<usize> = (0..total).collect();
        match perm_mode {
            1 => order.reverse(),
            2 => {
                // Deterministic interleaved permutation mixing u_g, x_{g,p}, and v_col.
                order.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761)) % 1_000_003);
            }
            _ => {}
        }

        let mut b = problem::builder::Builder::new();
        let mut raw_cols = Vec::with_capacity(total);
        // Pre-allocate with placeholder types then remap via logical index:
        // easier: create columns in permuted logical order directly.
        let mut logical_to_col = vec![problem::column::Id::new(0); total];
        for &log_idx in &order {
            let cid = if log_idx == groups + 2 {
                b.add_integer(0, i64::try_from(groups.saturating_sub(1)).unwrap_or(1))
                    .expect("excess")
            } else if log_idx == groups + 3 {
                b.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                    .expect("tmax")
            } else {
                b.add_binary().expect("bin")
            };
            if let Some(slot) = logical_to_col.get_mut(log_idx) {
                *slot = cid;
            }
            raw_cols.push(cid);
        }
        let _ = raw_cols;

        let u_cols: Vec<_> = (0..groups)
            .filter_map(|g| logical_to_col.get(g).copied())
            .collect();
        let v_col = logical_to_col.get(groups).copied().expect("v");
        let v_off = logical_to_col.get(groups + 1).copied().expect("v_off");
        let excess = logical_to_col.get(groups + 2).copied().expect("excess");
        let t_max = logical_to_col.get(groups + 3).copied().expect("tmax");

        let tag = problem::constraint::Tag::new(0);
        b.add_linear(
            [(v_col, 1_i64), (v_off, 1_i64)],
            problem::scalar::LinearRange::eq(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("v_sum");

        let mut excess_terms: Vec<_> = u_cols.iter().map(|&u| (u, 1_i64)).collect();
        excess_terms.push((excess, -1_i64));
        b.add_linear(
            excess_terms,
            problem::scalar::LinearRange::le(1_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("cond_card");

        b.add_indicator(
            v_off,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(excess, 1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(tag),
        )
        .expect("ind");

        b.add_linear(
            u_cols.iter().map(|&u| (u, 1_i64)),
            problem::scalar::LinearRange::le(i64::try_from(k_cap).unwrap_or(2)),
            problem::constraint::Origin::Model(tag),
        )
        .expect("u_cap");

        let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
        let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
            vec![vec![(t_max, -1_i64)]; groups];
        let mut cost_terms = Vec::new();

        for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
            let x_col = logical_to_col.get(n_base + x_idx).copied().expect("x");
            let u_g = u_cols.get(g).copied().expect("u_g");
            b.add_linear(
                [(x_col, 1_i64), (u_g, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub");
            if let Some(ir) = item_rows.get_mut(p) {
                ir.push((x_col, 1_i64));
            }
            if let Some(er) = epi_rows.get_mut(g) {
                let dur = i64::try_from(((g + p) % 17) + 4).unwrap_or(5);
                er.push((x_col, dur));
            }
            let cost = i64::try_from(((g * 3 + p) % 6) + 1).unwrap_or(1);
            cost_terms.push((x_col, cost));
        }

        if perm_mode == 1 {
            item_rows.reverse();
            epi_rows.reverse();
        }
        for er in epi_rows {
            b.add_linear(
                er,
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("epi");
        }
        for ir in item_rows {
            b.add_linear(
                ir,
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("item");
        }

        b.add_level(
            problem::objective::Sense::Minimize,
            [(v_col, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");
        b.add_level(
            problem::objective::Sense::Minimize,
            cost_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l1");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(t_max, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l2");

        b.build().expect("prob")
    }

    #[test]
    fn conditional_covering_refutes_v_zero_across_scaling_ladder_and_permutations() {
        for &(items, groups, k_cap) in &[(30_usize, 15_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
            for perm_mode in [0_usize, 1, 2] {
                let prob = build_conditional_cover_problem(items, groups, k_cap, perm_mode);
                let mut clk1 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let out1 = presolve::Presolve::run(
                    &prob,
                    policy::PresolvePolicy::default(),
                    space::Acceptance::Every,
                    None,
                    None,
                    &mut clk1,
                )
                .expect("presolve ok");
                let mut clk2 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let out2 = presolve::Presolve::run(
                    &prob,
                    policy::PresolvePolicy::default(),
                    space::Acceptance::Every,
                    None,
                    None,
                    &mut clk2,
                )
                .expect("presolve repeat ok");

                let (record::Outcome::Reduced(red1), record::Outcome::Reduced(red2)) = (out1, out2)
                else {
                    panic!("expected Reduced for ({items}x{groups}, K={k_cap}, perm={perm_mode})");
                };

                let ws2 = crate::presolve::working::Working::from_problem(
                    &prob,
                    None,
                    &mut clock::DetClock::new(
                        clock::WorkerId::MAIN,
                        clock::FamilyWeights::default(),
                    ),
                )
                .expect("ws2");
                let imp2 = crate::kernel::structure::ImplicationTable::new();
                let mut c2 =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
                let mut eng2 = crate::presolve::disjunctive::SparseBranchEngine::new(&ws2, &mut c2);
                let (inds, _) = super::rank_binary_probe_candidates(&ws2);
                let mut cond_cover_wu = 0_u64;
                for &ic in &inds {
                    let out1 = eng2.probe_branch(&ws2, &imp2, ic, 1, None, &mut c2);
                    if let crate::presolve::disjunctive::BranchOutcome::Feasible { ref changes } =
                        out1
                    {
                        let t1 = c2.spent_sub_ticks();
                        let ref_res =
                            crate::presolve::cover::check_conditional_covering_refutation(
                                &ws2,
                                &mut eng2,
                                &imp2,
                                crate::presolve::cover::ProbeRefutationContext {
                                    probe_col: ic,
                                    probe_val: 1,
                                    changes,
                                },
                                None,
                                &mut c2,
                            )
                            .expect("cover ok");
                        cond_cover_wu = clock::DetClock::sub_ticks_to_work_units(
                            c2.spent_sub_ticks().saturating_sub(t1),
                        );
                        assert!(ref_res.is_some());
                    }
                }
                assert!(
                    cond_cover_wu < 50_000,
                    "expected conditional covering < 50k WU for ({items}x{groups}, K={k_cap}, perm={perm_mode}), got {cond_cover_wu} WU"
                );
                assert!(
                    red1.counts.probing_fixings >= 1,
                    "expected probing fixing for ({items}x{groups}, K={k_cap}, perm={perm_mode})"
                );
                let objs = red1.problem.objectives();
                let l0_empty = objs.levels().next().is_some_and(|(_, lvl)| {
                    lvl.offset() == 1
                        && objs
                            .objective(lvl.objective())
                            .is_some_and(|obj| obj.terms().is_empty())
                });
                assert!(
                    l0_empty,
                    "expected v_col fixed to 1 for ({items}x{groups}, K={k_cap}, perm={perm_mode})"
                );
                assert_eq!(red1.counts.work_sub_ticks, red2.counts.work_sub_ticks);
                assert_eq!(red1.counts.probing_fixings, red2.counts.probing_fixings);
            }
        }
    }
}
