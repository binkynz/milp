//! Probe outcome harvesting, fixing application, implication recording, and aggregation.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem, space};
use milp_model::kernel;

use super::super::{disjunctive, record, reduce, working};

pub(super) struct BranchFixOutcome {
    pub(super) reductions: u64,
    pub(super) changed_cols: Vec<u32>,
}

pub(super) struct HarvestOutcome {
    pub(super) reductions: u64,
    pub(super) changed_cols: Vec<u32>,
    pub(super) rewritten_cols: Vec<u32>,
}

pub(super) fn apply_implied_branch_fixing(
    ws: &mut working::Working,
    col_slot: u32,
    fixed_val: i64,
    infeasible_val: i64,
    witness: Option<problem::constraint::Id>,
    changes: &[disjunctive::BranchChange],
) -> Result<BranchFixOutcome, record::Contradiction> {
    ws.log.probe_observations.push(record::ProbeObservation {
        column: col_slot,
        value: infeasible_val,
        verdict: record::ProbeVerdict::Infeasible,
        implied: Vec::new(),
    });
    let mut reductions = 0_u64;
    let mut changed_cols = Vec::new();
    match ws.fix_column(col_slot, fixed_val, record::Fixing::Probed, witness) {
        working::BoundUpdate::Infeasible => {
            return Err(ws
                .log
                .contradiction
                .clone()
                .unwrap_or(record::Contradiction::Column {
                    column: problem::column::Id::new(col_slot),
                    row: witness,
                }));
        }
        working::BoundUpdate::Updated => {
            ws.log.counts.probing_fixings = ws.log.counts.probing_fixings.saturating_add(1);
            reductions = reductions.saturating_add(1);
            changed_cols.push(col_slot);
        }
        working::BoundUpdate::Unchanged => {}
    }
    for ch in changes {
        if ch.col == col_slot {
            continue;
        }
        let mut col_changed = false;
        for (side, val) in [
            (domain::Side::Lower, ch.lower),
            (domain::Side::Upper, ch.upper),
        ] {
            match ws.tighten_bound(ch.col, side, val, record::Fixing::Probed, witness) {
                working::BoundUpdate::Infeasible => {
                    return Err(ws.log.contradiction.clone().unwrap_or(
                        record::Contradiction::Column {
                            column: problem::column::Id::new(ch.col),
                            row: witness,
                        },
                    ));
                }
                working::BoundUpdate::Updated => {
                    reductions = reductions.saturating_add(1);
                    col_changed = true;
                }
                working::BoundUpdate::Unchanged => {}
            }
        }
        if col_changed {
            changed_cols.push(ch.col);
        }
    }

    Ok(BranchFixOutcome {
        reductions,
        changed_cols,
    })
}

pub(super) fn record_feasible_probe(
    ws: &mut working::Working,
    implications: &mut kernel::structure::ImplicationTable,
    col_slot: u32,
    val: i64,
    changes: &[disjunctive::BranchChange],
    validity: space::validity::Validity,
) -> bool {
    let mut learned = Vec::new();
    let mut pending_edges = Vec::new();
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
        let Some(&orig) = ws.cols.boxes.get(ch.col as usize) else {
            continue;
        };
        let Some(&open) = ws.cols.opens.get(ch.col as usize) else {
            continue;
        };
        if open.lower_open || ch.lower > orig.lower() {
            learned.push((ch.col, domain::Side::Lower, ch.lower));
            pending_edges.push(kernel::structure::ImplicationEdge {
                trigger,
                implied: kernel::trail::Literal::lower(problem::column::Id::new(ch.col), ch.lower),
                support: None,
                validity,
            });
        }
        if open.upper_open || ch.upper < orig.upper() {
            learned.push((ch.col, domain::Side::Upper, ch.upper));
            pending_edges.push(kernel::structure::ImplicationEdge {
                trigger,
                implied: kernel::trail::Literal::upper(problem::column::Id::new(ch.col), ch.upper),
                support: None,
                validity,
            });
        }
    }
    if learned.is_empty()
        || ws.log.probe_observations.iter().any(|obs| {
            obs.column == col_slot
                && obs.value == val
                && obs.verdict == record::ProbeVerdict::Feasible
                && obs.implied == learned
        })
    {
        return false;
    }

    for edge in pending_edges {
        implications.insert(edge);
    }
    ws.log.probe_observations.push(record::ProbeObservation {
        column: col_slot,
        value: val,
        verdict: record::ProbeVerdict::Feasible,
        implied: learned,
    });

    true
}

/// Reusable stamp-indexed scratch table matching `c0` branch bounds in `O(1)`.
#[derive(Default)]
pub(super) struct CommonScratch {
    stamp: Vec<u32>,
    vals: Vec<(i64, i64)>,
    cur: u32,
}

impl CommonScratch {
    fn prepare(&mut self, num_cols: usize) -> u32 {
        if self.stamp.len() < num_cols {
            self.stamp.resize(num_cols, 0);
            self.vals.resize(num_cols, (0, 0));
        }
        if self.cur >= u32::MAX - 2 {
            self.stamp.fill(0);
            self.cur = 0;
        }
        self.cur = self.cur.saturating_add(1);
        self.cur
    }

    fn insert(&mut self, col: u32, bounds: (i64, i64), stamp: u32) {
        let idx = col as usize;
        if let (Some(st), Some(v)) = (self.stamp.get_mut(idx), self.vals.get_mut(idx)) {
            *st = stamp;
            *v = bounds;
        }
    }

    fn get(&self, col: u32, stamp: u32) -> Option<(i64, i64)> {
        let idx = col as usize;
        if self.stamp.get(idx).copied() == Some(stamp) {
            self.vals.get(idx).copied()
        } else {
            None
        }
    }
}

/// Reusable per-slice state for equivalence deduplication and branch-bound matching.
#[derive(Default)]
pub(super) struct HarvestState {
    emitted_equiv_pairs: BTreeSet<(u32, u32)>,
    common_scratch: CommonScratch,
}

pub(super) fn harvest_common_and_equiv(
    ws: &mut working::Working,
    probe_col: u32,
    c0: &[disjunctive::BranchChange],
    c1: &[disjunctive::BranchChange],
    acceptance: space::Acceptance,
    state: &mut HarvestState,
    clock: &mut clock::DetClock,
) -> Result<HarvestOutcome, record::Contradiction> {
    let emitted_equiv_pairs = &mut state.emitted_equiv_pairs;
    let scratch = &mut state.common_scratch;
    let stamp = scratch.prepare(ws.cols.boxes.len());
    for ch in c0 {
        scratch.insert(ch.col, (ch.lower, ch.upper), stamp);
    }

    let mut reductions = 0_u64;
    let mut changed_cols = Vec::new();
    let mut rewritten_cols = Vec::new();
    for ch1 in c1 {
        if ch1.col == probe_col {
            continue;
        }
        let Some((lo0, hi0)) = scratch.get(ch1.col, stamp) else {
            continue;
        };
        // Common tightening valid in BOTH feasible branches: [min(lo0, lo1), max(hi0, hi1)].
        let common_lo = lo0.min(ch1.lower);
        let common_hi = hi0.max(ch1.upper);

        let mut col_changed = false;
        match ws.tighten_bound(
            ch1.col,
            domain::Side::Lower,
            common_lo,
            record::Fixing::Probed,
            None,
        ) {
            working::BoundUpdate::Infeasible => {
                return Err(ws.log.contradiction.clone().unwrap_or(
                    record::Contradiction::Column {
                        column: problem::column::Id::new(ch1.col),
                        row: None,
                    },
                ));
            }
            working::BoundUpdate::Updated => {
                ws.log.counts.probing_fixings = ws.log.counts.probing_fixings.saturating_add(1);
                reductions = reductions.saturating_add(1);
                col_changed = true;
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
                return Err(ws.log.contradiction.clone().unwrap_or(
                    record::Contradiction::Column {
                        column: problem::column::Id::new(ch1.col),
                        row: None,
                    },
                ));
            }
            working::BoundUpdate::Updated => {
                ws.log.counts.probing_fixings = ws.log.counts.probing_fixings.saturating_add(1);
                reductions = reductions.saturating_add(1);
                col_changed = true;
            }
            working::BoundUpdate::Unchanged => {}
        }
        if col_changed {
            changed_cols.push(ch1.col);
        }

        if matches!(acceptance, space::Acceptance::Refusing)
            || lo0 != hi0
            || ch1.lower != ch1.upper
            || lo0 == ch1.lower
        {
            continue;
        }

        // Binary equivalence harvesting (`x_target == probe_col` or `1 - probe_col`).
        if ws.is_binary(ch1.col) {
            let ch1_open =
                ws.cols.col_guards.get(ch1.col as usize).copied() == Some(working::Guard::Open);
            let probe_open =
                ws.cols.col_guards.get(probe_col as usize).copied() == Some(working::Guard::Open);
            let pair = (probe_col.min(ch1.col), probe_col.max(ch1.col));
            if ch1.col != probe_col && (ch1_open || probe_open) && emitted_equiv_pairs.insert(pair)
            {
                let (target_col, source_col) = if ch1_open {
                    (ch1.col, probe_col)
                } else {
                    (probe_col, ch1.col)
                };
                let same = lo0 == 0 && ch1.lower == 1;
                let (source_coeff, rhs_val) = if same {
                    (-1_i64, 0_i128)
                } else {
                    (1_i64, 1_i128)
                };
                let terms = if target_col < source_col {
                    vec![(target_col, 1_i64), (source_col, source_coeff)]
                } else {
                    vec![(source_col, source_coeff), (target_col, 1_i64)]
                };
                let eq_row = working::WorkingRow {
                    terms,
                    lower: Some(rhs_val),
                    upper: Some(rhs_val),
                    live: true,
                    guard: working::Guard::Open,
                    origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
                    orig_id: None,
                    shadow_of_indicator: None,
                };
                ws.push_linear_row(eq_row);
                ws.log.records.push(record::Record::BinaryEquivalent {
                    target: problem::column::Id::new(target_col),
                    source: problem::column::Id::new(source_col),
                    relation: if same {
                        record::Relation::Equal
                    } else {
                        record::Relation::Complement
                    },
                });
                reductions = reductions.saturating_add(1);
            }
            continue;
        }

        // Non-binary affine probing aggregation: `x_target = at_zero + (at_one - at_zero) * probe_col`.
        if apply_probing_aggregation(ws, ch1.col, probe_col, lo0, ch1.lower, clock) {
            reductions = reductions.saturating_add(1);
            rewritten_cols.push(ch1.col);
        }
    }

    Ok(HarvestOutcome {
        reductions,
        changed_cols,
        rewritten_cols,
    })
}

fn apply_probing_aggregation(
    ws: &mut working::Working,
    target_col: u32,
    probe_col: u32,
    at_zero: i64,
    at_one: i64,
    clock: &mut clock::DetClock,
) -> bool {
    let Ok(t_idx) = usize::try_from(target_col) else {
        return false;
    };
    if ws.cols.eliminated.get(t_idx).copied().unwrap_or(true)
        || ws.cols.col_guards.get(t_idx).copied() != Some(working::Guard::Open)
        || ws.cols.level_cols.get(t_idx).copied().unwrap_or(false)
        || reduce::has_live_indicator_or_card(ws, t_idx)
    {
        return false;
    }
    let Some(delta) = at_one.checked_sub(at_zero) else {
        return false;
    };
    if delta == 0 || !domain::Coefficient::admits(i128::from(delta)) {
        return false;
    }
    let formula = working::Formula {
        column: target_col,
        denom: 1,
        rhs: i128::from(at_zero),
        terms: vec![(probe_col, delta)],
    };

    if !ws.substitute_affine_column_with_objectives(
        target_col,
        probe_col,
        at_zero,
        delta,
        working::OpenGuardPolicy::EnforceOpen,
        clock,
    ) {
        return false;
    }

    if let Some(elim) = ws.cols.eliminated.get_mut(t_idx) {
        *elim = true;
        ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
    }
    ws.log.records.push(record::Record::ProbingAggregated {
        column: problem::column::Id::new(target_col),
        binary: problem::column::Id::new(probe_col),
        at_zero,
        at_one,
    });
    ws.xform.push_substitute(formula);

    true
}
