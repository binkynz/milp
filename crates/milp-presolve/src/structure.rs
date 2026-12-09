//! Direct extraction of [`milp_lp::structure::Structure`] tables and graphs tagged with
//! [`milp_core::space::validity::Validity`].

use std::collections::BTreeSet;

use milp_core::domain;
use milp_core::model::{column, problem, row};
use milp_lp::structure;
use milp_lp::structure::{graph, tables};

use crate::clique;
use crate::clique::graph as clique_graph;
use crate::pass::probe as pass_probe;
use crate::postsolve;
use crate::scheduler;
use crate::settings;
use crate::working::row as working_row;

/// Populates a [`structure::Structure`] over `problem` honoring `mode` and cooperative
/// cancellation/work gating via `scheduler`, remapping probing history through `postsolve`.
///
/// Returns `None` if stopped by cooperative cancellation or scheduler work cap.
pub(crate) fn extract(
    problem: &problem::MipProblem,
    probe_observations: &[pass_probe::ProbeObservation],
    postsolve: &postsolve::Postsolve,
    mode: settings::StructureMode,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> Option<structure::Structure> {
    if mode == settings::StructureMode::Off {
        return Some(structure::Structure::new());
    }
    let validity = problem.validity();
    let boxes: Vec<domain::Bounds> = problem
        .columns()
        .iter()
        .map(|(_, c)| c.domain_bounds())
        .collect();
    let opens: Vec<working_row::Open> = problem
        .columns()
        .iter()
        .map(|(_, c)| working_row::Open::from_column(c))
        .collect();
    let kinds: Vec<column::Integrality> = problem
        .columns()
        .iter()
        .map(|(_, c)| c.integrality())
        .collect();
    let indicator_rows: BTreeSet<u32> = problem
        .indicators()
        .records()
        .iter()
        .map(|ind| ind.row().get())
        .collect();

    struct OwnedRowSlice {
        id: row::Id,
        terms: Vec<(u32, i64)>,
        lower: Option<i128>,
        upper: Option<i128>,
        placement: clique::RowPlacement,
    }

    let owned_rows: Vec<OwnedRowSlice> = problem
        .rows()
        .iter()
        .map(|(r_id, listed)| {
            let mut terms: Vec<(u32, i64)> =
                listed.terms().iter().map(|&(c, a)| (c.get(), a)).collect();
            terms.sort_unstable_by_key(|&(c, _)| c);
            let (lo, hi) = listed.domain_range().bounds();
            let placement = if !matches!(listed.origin(), row::Origin::Model(_))
                || indicator_rows.contains(&r_id.get())
            {
                clique::RowPlacement::Aside
            } else {
                clique::RowPlacement::Active
            };

            OwnedRowSlice {
                id: r_id,
                terms,
                lower: lo.map(i128::from),
                upper: hi.map(i128::from),
                placement,
            }
        })
        .collect();

    let col_view = working_row::ColumnView::new(&boxes, &opens, &kinds);
    let slices = || {
        owned_rows.iter().map(|slice| clique::RowSlice {
            id: slice.id,
            terms: &slice.terms,
            lower: slice.lower,
            upper: slice.upper,
            placement: slice.placement,
        })
    };
    let cancel = scheduler.cancel_token();
    let clique_table = clique::CliqueTable::extract(
        slices(),
        col_view,
        clique::MAX_CLIQUES,
        Some(scheduler),
        cancel,
    )?;
    let mut impl_graph = clique_graph::ImplicationGraph::new(boxes.len());
    if !impl_graph.populate_from_mode(
        slices(),
        &clique_table,
        col_view,
        clique_graph::CliquePopulation::RowsAndVubsOnly,
        Some(scheduler),
        cancel,
    ) {
        return None;
    }

    let mut out = structure::Structure::new();
    for c in clique_table.cliques() {
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        let members = c
            .literals
            .iter()
            .map(|lit| {
                let pol = match lit.polarity() {
                    clique::Polarity::Positive => graph::LiteralPolarity::Positive,
                    clique::Polarity::Negated => graph::LiteralPolarity::Negative,
                };
                graph::BinaryLiteral::new(column::Id::new(lit.column()), pol)
            })
            .collect();
        let sense = match c.kind {
            clique::CliqueKind::AtMostOne => graph::CliqueSense::AtMostOne,
            clique::CliqueKind::ExactlyOne => graph::CliqueSense::ExactlyOne,
        };
        out.cliques.insert(graph::CliqueRecord::new(
            members,
            sense,
            Some(c.row),
            validity,
        ));
    }

    // Export binary-literal and VUB implications from `ImplicationGraph`.
    for col_idx in 0..boxes.len() {
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        let Ok(col_slot) = u32::try_from(col_idx) else {
            break;
        };
        let Some(&col_b) = boxes.get(col_idx) else {
            continue;
        };
        let Some(&col_o) = opens.get(col_idx) else {
            continue;
        };
        let Some(&col_k) = kinds.get(col_idx) else {
            continue;
        };
        if col_k != column::Integrality::Integer
            || !col_o.both_bounded()
            || col_b.lower() != 0
            || col_b.upper() != 1
        {
            continue;
        }
        let col_id = column::Id::new(col_slot);
        let zero_lit = clique::Literal::new(col_slot, clique::Polarity::Negated);
        let one_lit = clique::Literal::new(col_slot, clique::Polarity::Positive);
        let zero_conseqs = zero_lit
            .map(|l| collect_consequences(&impl_graph, l, &boxes))
            .unwrap_or_default();
        let one_conseqs = one_lit
            .map(|l| collect_consequences(&impl_graph, l, &boxes))
            .unwrap_or_default();
        let pairs = zero_conseqs.len().max(one_conseqs.len());
        for i in 0..pairs {
            let z = zero_conseqs.get(i).copied();
            let o = one_conseqs.get(i).copied();
            let bound_z = z.map(|(b, _)| b);
            let bound_o = o.map(|(b, _)| b);
            let wit = z.and_then(|(_, w)| w).or_else(|| o.and_then(|(_, w)| w));
            out.implications.insert(graph::ImplicationRecord::new(
                col_id, bound_z, bound_o, wit, validity,
            ));
        }
    }

    // Extract VUB records `variable <= factor * binary + offset` from 2-var rows.
    for slice in &owned_rows {
        let terms = &slice.terms;
        let lo_opt = slice.lower;
        let hi_opt = slice.upper;
        if slice.placement == clique::RowPlacement::Aside {
            continue;
        }
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        if terms.len() != 2 {
            continue;
        }
        let [(c0, a0), (c1, a1)] = terms.as_slice() else {
            continue;
        };
        if *a0 == 0 || *a1 == 0 {
            continue;
        }
        let (Some(i0), Some(i1)) = (usize::try_from(*c0).ok(), usize::try_from(*c1).ok()) else {
            continue;
        };
        let is_bin = |idx: usize| -> bool {
            kinds.get(idx).copied() == Some(column::Integrality::Integer)
                && opens.get(idx).is_some_and(|o| o.both_bounded())
                && boxes
                    .get(idx)
                    .is_some_and(|b| b.lower() == 0 && b.upper() == 1)
        };
        let b0 = is_bin(i0);
        let b1 = is_bin(i1);
        if b0 == b1 {
            continue;
        }
        let ((bin_slot, a_bin), (var_slot, a_var)) = if b0 {
            ((*c0, i128::from(*a0)), (*c1, i128::from(*a1)))
        } else {
            ((*c1, i128::from(*a1)), (*c0, i128::from(*a0)))
        };
        let bin_id = column::Id::new(bin_slot);
        let var_id = column::Id::new(var_slot);
        // Only an upper bound on `var` (`a_var * var + a_bin * bin <= hi` with `a_var > 0`, or
        // `a_var * var + a_bin * bin >= lo` with `a_var < 0`) produces `var <= factor * bin + offset`.
        let upper_rhs = if a_var > 0 {
            hi_opt
        } else if a_var < 0 {
            lo_opt
        } else {
            None
        };
        if let Some(bound_rhs) = upper_rhs
            && bound_rhs % a_var == 0
            && a_bin % a_var == 0
            && let (Some(factor), Some(offset)) = (
                a_bin.checked_neg().and_then(|n| n.checked_div(a_var)),
                bound_rhs.checked_div(a_var),
            )
        {
            out.vubs.insert(tables::VubEntry::new(
                var_id, bin_id, factor, offset, validity,
            ));
        }
    }

    if !classify_problem_rows(problem, &mut out.row_classes, scheduler) {
        return None;
    }

    // Export constraint locks per column.
    let mut locks = vec![working_row::Locks::default(); boxes.len()];
    for slice in &owned_rows {
        let has_lo = working_row::SideBound::from_present(slice.lower.is_some());
        let has_hi = working_row::SideBound::from_present(slice.upper.is_some());
        for &(col_slot, coeff) in &slice.terms {
            if let Ok(idx) = usize::try_from(col_slot)
                && let Some(entry) = locks.get_mut(idx)
            {
                entry.add_term(coeff, has_lo, has_hi);
            }
        }
    }
    for (col_idx, lock) in locks.into_iter().enumerate() {
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        if let Ok(col_slot) = u32::try_from(col_idx) {
            out.locks.insert(tables::LockEntry::new(
                column::Id::new(col_slot),
                tables::LockCounts::new(lock.down(), lock.up()),
                validity,
            ));
        }
    }

    // Export remapped probing deductions whose variables survived reduction.
    for obs in probe_observations {
        if !scheduler.step_detection(1).is_continue() {
            return None;
        }
        let orig_bin = column::Id::new(obs.column);
        let Some(postsolve::Fate::Kept(red_bin)) = postsolve.status(orig_bin) else {
            continue;
        };
        if postsolve.stands(red_bin) {
            continue;
        }
        let implied: Vec<graph::BoundImplication> = obs
            .implied
            .iter()
            .filter_map(|imp| {
                let Some(postsolve::Fate::Kept(red_c)) =
                    postsolve.status(column::Id::new(imp.column))
                else {
                    return None;
                };
                if postsolve.stands(red_c) {
                    return None;
                }
                Some(graph::BoundImplication::new(red_c, imp.side, imp.value))
            })
            .collect();
        let is_infeasible = obs.verdict == pass_probe::ProbeBranchVerdict::Infeasible;
        let outcome = if is_infeasible {
            graph::ProbingBranchOutcome::InfeasibleBranch
        } else {
            graph::ProbingBranchOutcome::Tightened
        };
        if is_infeasible || !implied.is_empty() {
            out.probing.insert(graph::ProbingDeduction::new(
                red_bin, obs.value, outcome, implied, validity,
            ));
        }
    }

    Some(out)
}

fn collect_consequences(
    graph: &clique_graph::ImplicationGraph,
    lit: clique::Literal,
    boxes: &[domain::Bounds],
) -> Vec<(graph::BoundImplication, Option<row::Id>)> {
    let mut out = Vec::new();
    for &(dest, wit) in graph.edges_of(lit) {
        let Ok(c_idx) = usize::try_from(dest.column()) else {
            continue;
        };
        let Some(&b) = boxes.get(c_idx) else {
            continue;
        };
        let (side, val) = match dest.polarity() {
            clique::Polarity::Positive => (domain::Side::Lower, b.upper()),
            clique::Polarity::Negated => (domain::Side::Upper, b.lower()),
        };
        let row_wit = match wit {
            clique_graph::Witness::Row(r) => Some(r),
            clique_graph::Witness::Probing => None,
        };
        out.push((
            graph::BoundImplication::new(column::Id::new(dest.column()), side, val),
            row_wit,
        ));
    }
    for ib in graph.bounds_of(lit) {
        let row_wit = match ib.witness {
            clique_graph::Witness::Row(r) => Some(r),
            clique_graph::Witness::Probing => None,
        };
        out.push((
            graph::BoundImplication::new(column::Id::new(ib.column), ib.side, ib.value),
            row_wit,
        ));
    }

    out
}

fn classify_problem_rows(
    problem: &problem::MipProblem,
    out: &mut tables::RowClasses,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) -> bool {
    let boxes: Vec<domain::Bounds> = problem
        .columns()
        .iter()
        .map(|(_, c)| c.domain_bounds())
        .collect();
    let opens: Vec<working_row::Open> = problem
        .columns()
        .iter()
        .map(|(_, c)| working_row::Open::from_column(c))
        .collect();
    let kinds: Vec<column::Integrality> = problem
        .columns()
        .iter()
        .map(|(_, c)| c.integrality())
        .collect();
    let validity = problem.validity();

    for (row_id, listed) in problem.rows().iter() {
        if !scheduler.step_detection(1).is_continue() {
            return false;
        }
        let terms: Vec<(u32, i64)> = listed.terms().iter().map(|&(c, a)| (c.get(), a)).collect();
        let mut length = 0_usize;
        let mut binaries = 0_usize;
        let mut integers = 0_usize;
        let mut all_unit = true;
        for &(col_slot, coeff) in &terms {
            if coeff == 0 {
                continue;
            }
            let Ok(idx) = usize::try_from(col_slot) else {
                continue;
            };
            let (Some(&b), Some(&o), Some(&k)) = (boxes.get(idx), opens.get(idx), kinds.get(idx))
            else {
                continue;
            };
            if o.both_bounded() && b.is_fixed() {
                continue;
            }
            length = length.saturating_add(1);
            if coeff.unsigned_abs() != 1 {
                all_unit = false;
            }
            if k == column::Integrality::Integer {
                integers = integers.saturating_add(1);
                if o.both_bounded() && b.lower() == 0 && b.upper() == 1 {
                    binaries = binaries.saturating_add(1);
                }
            }
        }

        let span = working_row::Span::over(&terms, &boxes, &opens);
        let (lo_opt, hi_opt) = listed.domain_range().bounds();
        for (side, bound_opt) in [(domain::Side::Lower, lo_opt), (domain::Side::Upper, hi_opt)] {
            let Some(rhs) = bound_opt else {
                continue;
            };
            let rhs_128 = i128::from(rhs);
            let (standing, unbounded_act) = match span {
                None => (tables::RowStanding::Unrepresentable, false),
                Some(s) => {
                    let (open_lo, open_hi) = s.open();
                    match side {
                        domain::Side::Lower => {
                            if open_hi == 0 && s.most() < rhs_128 {
                                (tables::RowStanding::Infeasible, false)
                            } else if open_lo == 0 && s.least() >= rhs_128 {
                                (tables::RowStanding::Redundant, false)
                            } else if length <= 1 {
                                (tables::RowStanding::Bound, open_hi > 0)
                            } else {
                                (tables::RowStanding::Candidate, open_hi > 0)
                            }
                        }
                        domain::Side::Upper => {
                            if open_lo == 0 && s.least() > rhs_128 {
                                (tables::RowStanding::Infeasible, false)
                            } else if open_hi == 0 && s.most() <= rhs_128 {
                                (tables::RowStanding::Redundant, false)
                            } else if length <= 1 {
                                (tables::RowStanding::Bound, open_lo > 0)
                            } else {
                                (tables::RowStanding::Candidate, open_lo > 0)
                            }
                        }
                    }
                }
            };
            let mut props = Vec::new();
            if length > 0 && binaries == length {
                props.push(tables::RowProperty::Binary);
                if all_unit {
                    props.push(tables::RowProperty::UnitBinary);
                }
                if length >= 2 {
                    props.push(tables::RowProperty::Knapsack);
                }
            } else if binaries > 0 && binaries < length {
                props.push(tables::RowProperty::MixedBinary);
                if length == 2 {
                    props.push(tables::RowProperty::VariableBound);
                }
            } else if integers == length && length >= 2 {
                props.push(tables::RowProperty::IntegerKnapsack);
            } else {
                props.push(tables::RowProperty::General);
            }
            if unbounded_act {
                props.push(tables::RowProperty::Unbounded);
            }
            out.insert(tables::RowClassRecord::new(
                row_id,
                side,
                standing,
                props,
                (length, binaries, integers),
                validity,
            ));
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::model::{builder, column, row};
    use milp_lp::structure as lp_structure;

    use crate::pass::probe as pass_probe;
    use crate::postsolve;
    use crate::postsolve::map;
    use crate::record;
    use crate::scheduler;
    use crate::settings;
    use crate::structure;

    #[test]
    fn extract_drops_probing_observations_referencing_merged_heads() {
        let mut orig_b = builder::Builder::new();
        let unit = domain::Bounds::new(0, 1).unwrap();
        let wide = domain::Bounds::new(0, 3).unwrap();
        let x0 = orig_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x1 = orig_b
            .column_domain(wide, column::Integrality::Integer)
            .unwrap();
        let x2 = orig_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x3 = orig_b
            .column_domain(wide, column::Integrality::Integer)
            .unwrap();
        let x4 = orig_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let x5 = orig_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let tag = row::Tag::new(0);
        orig_b
            .row_domain(
                vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1), (x5, 1)],
                domain::Range::AtLeast(1),
                row::Origin::Model(tag),
            )
            .unwrap();
        let _orig_prob = orig_b.build();

        // Reduced problem keeps x0 (merged head of x0+x2), x1 (merged head of x1+x3), x4, x5.
        let mut red_b = builder::Builder::new();
        let red_x0 = red_b
            .column_domain(
                domain::Bounds::new(0, 2).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let red_x1 = red_b
            .column_domain(
                domain::Bounds::new(0, 6).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let red_x4 = red_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        let red_x5 = red_b
            .column_domain(unit, column::Integrality::Integer)
            .unwrap();
        red_b
            .row_domain(
                vec![(red_x0, 1), (red_x1, 1), (red_x4, 1), (red_x5, 1)],
                domain::Range::AtLeast(1),
                row::Origin::Model(tag),
            )
            .unwrap();
        let reduced = red_b.build();

        let post = postsolve::Postsolve::new(
            map::Map::new(
                vec![
                    postsolve::Fate::Kept(red_x0),
                    postsolve::Fate::Kept(red_x1),
                    postsolve::Fate::Merged {
                        into: red_x0,
                        upper: 1,
                    },
                    postsolve::Fate::Merged {
                        into: red_x1,
                        upper: 3,
                    },
                    postsolve::Fate::Kept(red_x4),
                    postsolve::Fate::Kept(red_x5),
                ],
                vec![postsolve::RowFate::Kept {
                    row: row::Id::new(0),
                    constant: 0,
                }],
                vec![
                    map::Run::new(
                        red_x0,
                        vec![
                            map::RunMember {
                                column: x0,
                                upper: 1,
                                tie: None,
                            },
                            map::RunMember {
                                column: x2,
                                upper: 1,
                                tie: None,
                            },
                        ],
                    ),
                    map::Run::new(
                        red_x1,
                        vec![
                            map::RunMember {
                                column: x1,
                                upper: 3,
                                tie: None,
                            },
                            map::RunMember {
                                column: x3,
                                upper: 3,
                                tie: None,
                            },
                        ],
                    ),
                ],
                Vec::new(),
            ),
            vec![record::Record::Merged {
                column: x2,
                into: x0,
                upper: 1,
            }],
        );
        assert!(post.stands(red_x0));
        assert!(post.stands(red_x1));
        assert!(!post.stands(red_x4));
        assert!(!post.stands(red_x5));

        let observations = vec![
            pass_probe::ProbeObservation {
                column: x0.get(),
                value: 1,
                verdict: pass_probe::ProbeBranchVerdict::Feasible,
                implied: vec![pass_probe::ProbeImplication {
                    column: x4.get(),
                    side: domain::Side::Upper,
                    value: 0,
                }],
            },
            pass_probe::ProbeObservation {
                column: x0.get(),
                value: 0,
                verdict: pass_probe::ProbeBranchVerdict::Infeasible,
                implied: Vec::new(),
            },
            pass_probe::ProbeObservation {
                column: x4.get(),
                value: 1,
                verdict: pass_probe::ProbeBranchVerdict::Feasible,
                implied: vec![pass_probe::ProbeImplication {
                    column: x1.get(),
                    side: domain::Side::Upper,
                    value: 1,
                }],
            },
            pass_probe::ProbeObservation {
                column: x4.get(),
                value: 0,
                verdict: pass_probe::ProbeBranchVerdict::Feasible,
                implied: vec![
                    pass_probe::ProbeImplication {
                        column: x1.get(),
                        side: domain::Side::Upper,
                        value: 1,
                    },
                    pass_probe::ProbeImplication {
                        column: x5.get(),
                        side: domain::Side::Upper,
                        value: 0,
                    },
                ],
            },
        ];

        let mut work_clock =
            clock::WorkClock::new(clock::WorkerId::new(0), clock::FamilyWeights::uniform());
        let mut sched = scheduler::PresolveScheduler::new(&mut work_clock, None);
        let st = structure::extract(
            &reduced,
            &observations,
            &post,
            settings::StructureMode::Populate,
            &mut sched,
        )
        .unwrap();

        let recs = st.probing.records();
        assert_eq!(recs.len(), 1);
        let kept_rec = recs.first().unwrap();
        assert_eq!(kept_rec.binary, red_x4);
        assert_eq!(kept_rec.fixed_value, 0);
        assert_eq!(
            kept_rec.outcome,
            lp_structure::graph::ProbingBranchOutcome::Tightened
        );
        assert_eq!(
            kept_rec.implied,
            vec![lp_structure::graph::BoundImplication::new(
                red_x5,
                domain::Side::Upper,
                0
            )]
        );
        for rec in recs {
            assert!(!post.stands(rec.binary));
            assert!(rec.implied.iter().all(|imp| !post.stands(imp.column)));
        }
    }
}
