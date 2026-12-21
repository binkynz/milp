//! Problem metadata remapping and preserved structural extraction for reduced models.
//!
//! Remaps tie-breaking order, branching priorities, column/constraint annotations,
//! and identity keys onto reduced column/constraint indices, and merges surviving
//! cliques, GUB links, variable upper bounds, and root implications from presolve
//! analysis and probing observations.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, problem};
use milp_model::kernel;

use super::{clique, record, working};

pub(super) fn remap_tie(
    orig: &problem::metadata::TieOrder,
    orig_to_red: &[Option<problem::column::Id>],
) -> problem::metadata::TieOrder {
    let entries: Vec<_> = orig
        .entries()
        .iter()
        .filter_map(|e| {
            let red_c = orig_to_red.get(e.column().slot()).copied().flatten()?;
            Some(problem::metadata::TieEntry::new(
                e.coordinate(),
                red_c,
                e.scale(),
            ))
        })
        .collect();

    problem::metadata::TieOrder::new(entries)
}

pub(super) fn remap_priorities(
    orig: &problem::metadata::PriorityOrder,
    kept_orig_slots: &[usize],
) -> problem::metadata::PriorityOrder {
    if orig.classes().is_empty() && orig.indicators().is_none() {
        return problem::metadata::PriorityOrder::default();
    }
    let classes: Vec<_> = kept_orig_slots
        .iter()
        .map(|&s| orig.classes().get(s).copied().flatten())
        .collect();

    problem::metadata::PriorityOrder::new(classes, orig.indicators())
}

pub(super) fn remap_annotations(
    orig: &problem::metadata::Annotations,
    kept_orig_slots: &[usize],
    num_red_cons: usize,
    orig_cid_to_red: &BTreeMap<usize, problem::constraint::Id>,
) -> problem::metadata::Annotations {
    let mut entries = Vec::with_capacity(orig.entries().len());
    for entry in orig.entries() {
        match entry.target() {
            problem::metadata::AnnotationTarget::Columns => {
                let vals: Vec<_> = kept_orig_slots
                    .iter()
                    .map(|&s| entry.values().get(s).copied().flatten())
                    .collect();
                entries.push(problem::metadata::AnnotationEntry::new(
                    entry.key(),
                    entry.target(),
                    vals,
                ));
            }
            problem::metadata::AnnotationTarget::Constraints => {
                let mut vals = vec![None; num_red_cons];
                for (&orig_slot, &red_cid) in orig_cid_to_red {
                    if let Some(dst) = vals.get_mut(red_cid.slot()) {
                        *dst = entry.values().get(orig_slot).copied().flatten();
                    }
                }
                entries.push(problem::metadata::AnnotationEntry::new(
                    entry.key(),
                    entry.target(),
                    vals,
                ));
            }
        }
    }

    problem::metadata::Annotations::new(entries)
}

pub(super) fn remap_keys(
    orig: &problem::metadata::Keys,
    kept_orig_slots: &[usize],
    num_red_cons: usize,
    orig_cid_to_red: &BTreeMap<usize, problem::constraint::Id>,
) -> problem::metadata::Keys {
    if orig.is_empty() {
        return problem::metadata::Keys::default();
    }
    let col_keys: Vec<_> = kept_orig_slots
        .iter()
        .map(|&s| orig.columns().get(s).copied().flatten())
        .collect();
    let mut con_keys = vec![None; num_red_cons];
    for (&orig_slot, &red_cid) in orig_cid_to_red {
        if let Some(dst) = con_keys.get_mut(red_cid.slot()) {
            *dst = orig.constraints().get(orig_slot).copied().flatten();
        }
    }

    problem::metadata::Keys::new(col_keys, con_keys)
}

type ImplicationKey = (
    problem::column::Id,
    domain::Side,
    i64,
    problem::column::Id,
    domain::Side,
    i64,
);

pub(super) struct MergeContext<'a> {
    pub(super) km: &'a kernel::model::Model,
    pub(super) ws: &'a working::Working,
    pub(super) clique_structure: Option<&'a clique::CliqueAnalysis>,
    pub(super) orig_to_red: &'a [Option<problem::column::Id>],
    pub(super) orig_cid_to_red: &'a BTreeMap<usize, problem::constraint::Id>,
}

pub(super) fn merge_preserved_structure(
    structure: &mut kernel::structure::Structure,
    ctx: &MergeContext<'_>,
    clock: &mut clock::DetClock,
) {
    let ws = ctx.ws;
    let km = ctx.km;
    let orig_to_red = ctx.orig_to_red;
    let orig_cid_to_red = ctx.orig_cid_to_red;

    if (ctx.clique_structure.is_none() && ws.log.probe_observations.is_empty())
        || clock.is_frame_expired()
    {
        return;
    }

    let root_val = kernel::structure::global_validity();
    let cols = km.columns();

    let mut seen_cliques: BTreeMap<
        (
            Vec<kernel::structure::BinaryLiteral>,
            kernel::structure::CliqueSense,
        ),
        usize,
    > = BTreeMap::new();
    for (idx, rec) in structure.cliques.records().iter().enumerate() {
        seen_cliques.insert((rec.members.clone(), rec.sense), idx);
    }

    let mut seen_gubs: BTreeSet<(problem::column::Id, usize)> = structure
        .gubs
        .links()
        .iter()
        .map(|link| (link.target, link.clique_index))
        .collect();

    let mut seen_imps: BTreeSet<ImplicationKey> = structure
        .implications
        .edges()
        .iter()
        .map(|edge| {
            (
                edge.trigger.column,
                edge.trigger.side,
                edge.trigger.value,
                edge.implied.column,
                edge.implied.side,
                edge.implied.value,
            )
        })
        .collect();

    let seed_ops = structure
        .cliques
        .records()
        .len()
        .saturating_add(structure.gubs.links().len())
        .saturating_add(structure.implications.edges().len());
    if seed_ops > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(seed_ops.div_ceil(8)).unwrap_or(1),
        );
    }

    if let Some(ca) = ctx.clique_structure {
        let mut ca_clique_to_red = vec![None; ca.cliques.records().len()];
        for (ca_idx, rec) in ca.cliques.records().iter().enumerate() {
            if clock.is_frame_expired() {
                return;
            }
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(rec.members.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let mut mapped_members = Vec::with_capacity(rec.members.len());
            let mut all_dropped_falsified = true;
            for m in &rec.members {
                if let Some(red_c) = orig_to_red.get(m.column.slot()).copied().flatten()
                    && cols.get(red_c.slot()).is_some_and(|c| c.binary)
                {
                    mapped_members.push(kernel::structure::BinaryLiteral {
                        column: red_c,
                        polarity: m.polarity,
                    });
                } else {
                    let fixed = u32::try_from(m.column.slot())
                        .ok()
                        .and_then(|s| ws.fixed_value(s));
                    let is_falsified = fixed.is_some_and(|v| match m.polarity {
                        kernel::structure::BinaryPolarity::One => v == 0,
                        kernel::structure::BinaryPolarity::Zero => v == 1,
                    });
                    if !is_falsified {
                        all_dropped_falsified = false;
                    }
                }
            }
            mapped_members.sort();
            mapped_members.dedup();
            if mapped_members.len() < 2 {
                continue;
            }
            let sense = if matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne)
                && all_dropped_falsified
            {
                kernel::structure::CliqueSense::ExactlyOne
            } else {
                kernel::structure::CliqueSense::AtMostOne
            };
            let red_c_idx =
                if let Some(&existing) = seen_cliques.get(&(mapped_members.clone(), sense)) {
                    existing
                } else {
                    let inserted = structure.cliques.insert(kernel::structure::CliqueRecord {
                        members: mapped_members.clone(),
                        sense,
                        support: rec
                            .support
                            .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied()),
                        validity: root_val,
                    });
                    seen_cliques.insert((mapped_members, sense), inserted);
                    inserted
                };
            if let Some(slot) = ca_clique_to_red.get_mut(ca_idx) {
                *slot = Some(red_c_idx);
            }
        }

        for (l_idx, link) in ca.gubs.links().iter().enumerate() {
            if l_idx.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
                }
            }
            if let Some(red_target) = orig_to_red.get(link.target.slot()).copied().flatten()
                && let Some(red_clique_idx) =
                    ca_clique_to_red.get(link.clique_index).copied().flatten()
                && seen_gubs.insert((red_target, red_clique_idx))
            {
                structure.gubs.insert(kernel::structure::GubLink {
                    target: red_target,
                    clique_index: red_clique_idx,
                    support: link
                        .support
                        .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied()),
                    validity: root_val,
                });
            }
        }

        let clique_supports: BTreeSet<problem::constraint::Id> = structure
            .cliques
            .records()
            .iter()
            .filter_map(|rec| rec.support)
            .collect();
        let mut vub_pairs: BTreeSet<(problem::column::Id, problem::column::Id)> = BTreeSet::new();
        for col_slot in 0..km.num_cols() {
            if col_slot.is_multiple_of(16) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
                }
            }
            if let Ok(slot_u32) = u32::try_from(col_slot) {
                let col_id = problem::column::Id::new(slot_u32);
                for vub in structure.vubs.entries_of(col_id) {
                    vub_pairs.insert((vub.variable, vub.binary));
                }
            }
        }

        for (e_idx, edge) in ca.implications.edges().iter().enumerate() {
            if e_idx.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
                }
            }
            let Some(red_trig) = orig_to_red
                .get(edge.trigger.column.slot())
                .copied()
                .flatten()
            else {
                continue;
            };
            let Some(red_imp) = orig_to_red
                .get(edge.implied.column.slot())
                .copied()
                .flatten()
            else {
                continue;
            };
            if red_trig == red_imp || !cols.get(red_trig.slot()).is_some_and(|c| c.binary) {
                continue;
            }
            if !is_non_trivial_literal(cols, red_imp, edge.implied.side, edge.implied.value) {
                continue;
            }
            let red_support = edge
                .support
                .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied());
            if red_support.is_some_and(|rc| clique_supports.contains(&rc)) {
                continue;
            }
            let imp_is_bin = cols.get(red_imp.slot()).is_some_and(|c| c.binary);
            if !imp_is_bin
                && matches!(edge.implied.side, domain::Side::Upper)
                && vub_pairs.contains(&(red_imp, red_trig))
            {
                continue;
            }
            let key = (
                red_trig,
                edge.trigger.side,
                edge.trigger.value,
                red_imp,
                edge.implied.side,
                edge.implied.value,
            );
            if seen_imps.insert(key) {
                let _ = structure
                    .implications
                    .insert(kernel::structure::ImplicationEdge {
                        trigger: kernel::trail::Literal::new(
                            red_trig,
                            edge.trigger.side,
                            edge.trigger.value,
                        ),
                        implied: kernel::trail::Literal::new(
                            red_imp,
                            edge.implied.side,
                            edge.implied.value,
                        ),
                        support: red_support,
                        validity: root_val,
                    });
            }
        }
    }

    let mut imp_scan = 0_usize;
    for obs in &ws.log.probe_observations {
        if clock.is_frame_expired() {
            return;
        }
        if !matches!(obs.verdict, record::ProbeVerdict::Feasible) {
            continue;
        }
        let Some(red_trig) = orig_to_red.get(obs.column as usize).copied().flatten() else {
            continue;
        };
        if !cols.get(red_trig.slot()).is_some_and(|c| c.binary) {
            continue;
        }
        let trigger = if obs.value == 1 {
            kernel::trail::Literal::lower(red_trig, 1)
        } else if obs.value == 0 {
            kernel::trail::Literal::upper(red_trig, 0)
        } else {
            continue;
        };
        for &(imp_col, side, value) in &obs.implied {
            imp_scan = imp_scan.saturating_add(1);
            if imp_scan.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
                }
            }
            let Some(red_imp) = orig_to_red.get(imp_col as usize).copied().flatten() else {
                continue;
            };
            if red_imp == red_trig || !is_non_trivial_literal(cols, red_imp, side, value) {
                continue;
            }
            let key = (red_trig, trigger.side, trigger.value, red_imp, side, value);
            if seen_imps.insert(key) {
                let _ = structure
                    .implications
                    .insert(kernel::structure::ImplicationEdge {
                        trigger,
                        implied: kernel::trail::Literal::new(red_imp, side, value),
                        support: None,
                        validity: root_val,
                    });
            }
        }
    }
}

fn is_non_trivial_literal(
    cols: &[kernel::model::ColumnSpec],
    col: problem::column::Id,
    side: domain::Side,
    value: i64,
) -> bool {
    let Some(spec) = cols.get(col.slot()) else {
        return false;
    };
    match side {
        domain::Side::Lower => spec.lower.finite().is_none_or(|lo| value > lo),
        domain::Side::Upper => spec.upper.finite().is_none_or(|hi| value < hi),
    }
}
