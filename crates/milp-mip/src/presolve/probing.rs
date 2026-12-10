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
    total_impact_inv: usize,
    ind_impact_inv: usize,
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

    let mut progress = false;
    let mut engine = disjunctive::SparseBranchEngine::new(ws, clock);

    // Phase A: Generalized conditional cardinality covering refutations (sum y_s <= K, K >= 1).
    let groups = cover::extract_covering_groups(ws);
    if !groups.is_empty() {
        progress |= cover::run_cardinality_covering_refutations(
            ws,
            &mut engine,
            implications,
            &groups,
            cancel,
            clock,
        )?;
        if progress {
            engine.refresh_base(ws, clock);
        }
    }

    // Phase B: Rank ALL unfixed binary columns cleanly without arbitrary cutoff caps.
    let candidates = rank_binary_probe_candidates(ws);
    let root_val = kernel::structure::global_validity();

    for col_slot in candidates {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return Ok(progress);
        }
        if !ws.is_binary(col_slot) {
            continue;
        }
        ws.counts.columns_probed = ws.counts.columns_probed.saturating_add(1);

        let out_0 = engine.probe_branch(ws, implications, col_slot, 0, cancel, clock);
        let out_1 = engine.probe_branch(ws, implications, col_slot, 1, cancel, clock);

        match (out_0, out_1) {
            (disjunctive::BranchOutcome::Interrupted, _)
            | (_, disjunctive::BranchOutcome::Interrupted) => return Ok(progress),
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
                ws.probe_observations.push(record::ProbeObservation {
                    column: col_slot,
                    value: 0,
                    verdict: record::ProbeVerdict::Infeasible,
                    implied: Vec::new(),
                });
                match ws.fix_column(col_slot, 1, record::Fixing::Probed, witness) {
                    working::BoundUpdate::Infeasible => {
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(col_slot),
                                row: witness,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated => {
                        ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                        progress = true;
                    }
                    working::BoundUpdate::Unchanged => {}
                }
                // Apply surviving branch `col = 1` implied bounds directly!
                for ch in changes {
                    if ch.col == col_slot {
                        continue;
                    }
                    if ws.tighten_bound(
                        ch.col,
                        domain::Side::Lower,
                        ch.lower,
                        record::Fixing::Probed,
                        witness,
                    ) == working::BoundUpdate::Infeasible
                    {
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(ch.col),
                                row: witness,
                            },
                        ));
                    }
                    if ws.tighten_bound(
                        ch.col,
                        domain::Side::Upper,
                        ch.upper,
                        record::Fixing::Probed,
                        witness,
                    ) == working::BoundUpdate::Infeasible
                    {
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(ch.col),
                                row: witness,
                            },
                        ));
                    }
                }
                engine.refresh_base(ws, clock);
            }
            (
                disjunctive::BranchOutcome::Feasible { changes },
                disjunctive::BranchOutcome::Infeasible { witness },
            ) => {
                ws.probe_observations.push(record::ProbeObservation {
                    column: col_slot,
                    value: 1,
                    verdict: record::ProbeVerdict::Infeasible,
                    implied: Vec::new(),
                });
                match ws.fix_column(col_slot, 0, record::Fixing::Probed, witness) {
                    working::BoundUpdate::Infeasible => {
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(col_slot),
                                row: witness,
                            },
                        ));
                    }
                    working::BoundUpdate::Updated => {
                        ws.counts.probing_fixings = ws.counts.probing_fixings.saturating_add(1);
                        progress = true;
                    }
                    working::BoundUpdate::Unchanged => {}
                }
                for ch in changes {
                    if ch.col == col_slot {
                        continue;
                    }
                    if ws.tighten_bound(
                        ch.col,
                        domain::Side::Lower,
                        ch.lower,
                        record::Fixing::Probed,
                        witness,
                    ) == working::BoundUpdate::Infeasible
                    {
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(ch.col),
                                row: witness,
                            },
                        ));
                    }
                    if ws.tighten_bound(
                        ch.col,
                        domain::Side::Upper,
                        ch.upper,
                        record::Fixing::Probed,
                        witness,
                    ) == working::BoundUpdate::Infeasible
                    {
                        return Err(ws.contradiction.clone().unwrap_or(
                            record::Contradiction::Column {
                                column: problem::column::Id::new(ch.col),
                                row: witness,
                            },
                        ));
                    }
                }
                engine.refresh_base(ws, clock);
            }
            (
                disjunctive::BranchOutcome::Feasible { changes: c0 },
                disjunctive::BranchOutcome::Feasible { changes: c1 },
            ) => {
                record_feasible_probe(ws, implications, col_slot, 0, &c0, root_val);
                record_feasible_probe(ws, implications, col_slot, 1, &c1, root_val);
                let harvested = harvest_common_and_equiv(ws, col_slot, &c0, &c1, acceptance)?;
                if harvested {
                    progress = true;
                    engine.refresh_base(ws, clock);
                }
            }
        }
    }

    Ok(progress)
}

fn rank_binary_probe_candidates(ws: &working::Working) -> Vec<u32> {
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
            total_impact_inv: usize::MAX.saturating_sub(total_impact),
            ind_impact_inv: usize::MAX.saturating_sub(ind_impact),
            card_count_inv: usize::MAX.saturating_sub(card_cnt),
            col_slot,
        });
    }
    keyed.sort_unstable();

    keyed.into_iter().map(|k| k.col_slot).collect()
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
