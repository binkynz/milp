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

/// Column-index remapping from original slots to reduced column identifiers.
#[derive(Clone, Copy)]
pub(super) struct ColumnMap<'a> {
    pub(super) orig_to_red: &'a [Option<problem::column::Id>],
    pub(super) kept_orig_slots: &'a [usize],
}

/// Constraint-index remapping from original constraint slots to reduced identifiers.
#[derive(Clone, Copy)]
pub(super) struct ConstraintMap<'a> {
    pub(super) count: usize,
    pub(super) orig_to_red: &'a BTreeMap<usize, problem::constraint::Id>,
}

pub(super) fn remap_tie(
    orig: &problem::metadata::TieOrder,
    cols: ColumnMap<'_>,
) -> problem::metadata::TieOrder {
    let entries: Vec<_> = orig
        .entries()
        .iter()
        .filter_map(|e| {
            let red_c = cols.orig_to_red.get(e.column().slot()).copied().flatten()?;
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
    cols: ColumnMap<'_>,
) -> problem::metadata::PriorityOrder {
    if orig.classes().is_empty() && orig.indicators().is_none() {
        return problem::metadata::PriorityOrder::default();
    }
    let classes: Vec<_> = cols
        .kept_orig_slots
        .iter()
        .map(|&s| orig.classes().get(s).copied().flatten())
        .collect();

    problem::metadata::PriorityOrder::new(classes, orig.indicators())
}

pub(super) fn remap_annotations(
    orig: &problem::metadata::Annotations,
    cols: ColumnMap<'_>,
    cons: ConstraintMap<'_>,
) -> problem::metadata::Annotations {
    let mut entries = Vec::with_capacity(orig.entries().len());
    for entry in orig.entries() {
        match entry.target() {
            problem::metadata::AnnotationTarget::Columns => {
                let vals: Vec<_> = cols
                    .kept_orig_slots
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
                let mut vals = vec![None; cons.count];
                for (&orig_slot, &red_cid) in cons.orig_to_red {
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
    cols: ColumnMap<'_>,
    cons: ConstraintMap<'_>,
) -> problem::metadata::Keys {
    if orig.is_empty() {
        return problem::metadata::Keys::default();
    }
    let col_keys: Vec<_> = cols
        .kept_orig_slots
        .iter()
        .map(|&s| orig.columns().get(s).copied().flatten())
        .collect();
    let mut con_keys = vec![None; cons.count];
    for (&orig_slot, &red_cid) in cons.orig_to_red {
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
    let mut merged_reps = vec![false; ws.cols.boxes.len()];
    let mut any_merged_rep = false;
    for m in ws.xform.merges() {
        if let Some(flag) = merged_reps.get_mut(m.rep as usize) {
            *flag = true;
            any_merged_rep = true;
        }
    }

    let clique_key = |members: &[kernel::structure::BinaryLiteral],
                      sense: kernel::structure::CliqueSense|
     -> Option<(
        kernel::structure::BinaryLiteral,
        kernel::structure::BinaryLiteral,
        usize,
        kernel::structure::CliqueSense,
    )> {
        let (&first, &last) = (members.first()?, members.last()?);
        Some((first, last, members.len(), sense))
    };
    let records = structure.cliques.records();
    let bucket_lookup = |bucket: &[usize],
                         recs: &[kernel::structure::CliqueRecord],
                         target: &[kernel::structure::BinaryLiteral]|
     -> Result<usize, usize> {
        bucket.binary_search_by(|&idx| {
            recs.get(idx).map_or(std::cmp::Ordering::Less, |r| {
                r.members.as_slice().cmp(target)
            })
        })
    };
    let mut seen_cliques: BTreeMap<
        (
            kernel::structure::BinaryLiteral,
            kernel::structure::BinaryLiteral,
            usize,
            kernel::structure::CliqueSense,
        ),
        Vec<usize>,
    > = BTreeMap::new();
    for (idx, rec) in records.iter().enumerate() {
        if let Some(key) = clique_key(&rec.members, rec.sense) {
            let bucket = seen_cliques.entry(key).or_default();
            match bucket_lookup(bucket, records, &rec.members) {
                Ok(pos) => {
                    if let Some(slot) = bucket.get_mut(pos) {
                        *slot = idx;
                    }
                }
                Err(pos) => bucket.insert(pos, idx),
            }
        }
    }

    let mut seen_gubs: BTreeSet<(problem::column::Id, kernel::structure::CliqueId)> = structure
        .gubs
        .links()
        .iter()
        .map(|link| (link.target, link.clique_index))
        .collect();

    let mut seen_imps: Option<BTreeSet<ImplicationKey>> = None;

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
                let is_merged_rep =
                    any_merged_rep && merged_reps.get(m.column.slot()).copied().unwrap_or(false);
                if !is_merged_rep
                    && let Some(red_c) = orig_to_red.get(m.column.slot()).copied().flatten()
                    && cols.get(red_c.slot()).is_some_and(|c| c.binary)
                {
                    mapped_members.push(kernel::structure::BinaryLiteral {
                        column: red_c,
                        polarity: m.polarity,
                    });
                } else {
                    let fixed = if is_merged_rep {
                        None
                    } else {
                        u32::try_from(m.column.slot())
                            .ok()
                            .and_then(|s| ws.fixed_value(s))
                    };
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
            let Some(key) = clique_key(&mapped_members, sense) else {
                continue;
            };
            let lookup = seen_cliques
                .get(&key)
                .map(|bucket| bucket_lookup(bucket, structure.cliques.records(), &mapped_members));
            let red_c_idx = if let Some(Ok(pos)) = lookup
                && let Some(idx) = seen_cliques
                    .get(&key)
                    .and_then(|bucket| bucket.get(pos).copied())
            {
                idx
            } else {
                let inserted = structure.cliques.insert(kernel::structure::CliqueRecord {
                    members: mapped_members,
                    sense,
                    support: rec
                        .support
                        .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied()),
                    validity: root_val,
                });
                let bucket = seen_cliques.entry(key).or_default();
                if let Some(Err(pos)) = lookup {
                    bucket.insert(pos, inserted);
                } else {
                    bucket.push(inserted);
                }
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
            if any_merged_rep
                && merged_reps
                    .get(link.target.slot())
                    .copied()
                    .unwrap_or(false)
            {
                continue;
            }
            if let Some(red_target) = orig_to_red.get(link.target.slot()).copied().flatten()
                && let Some(red_clique_idx) = ca_clique_to_red
                    .get(link.clique_index.slot())
                    .copied()
                    .flatten()
                && seen_gubs.insert((red_target, kernel::structure::CliqueId::new(red_clique_idx)))
            {
                structure.gubs.insert(kernel::structure::GubLink {
                    target: red_target,
                    clique_index: kernel::structure::CliqueId::new(red_clique_idx),
                    support: link
                        .support
                        .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied()),
                    validity: root_val,
                });
            }
        }

        let mut clique_supports: Vec<bool> = Vec::new();
        for rec in structure.cliques.records() {
            if let Some(cid) = rec.support {
                if cid.slot() >= clique_supports.len()
                    && let Some(len) = cid.slot().checked_add(1)
                {
                    clique_supports.resize(len, false);
                }
                if let Some(flag) = clique_supports.get_mut(cid.slot()) {
                    *flag = true;
                }
            }
        }
        let mut vub_pairs: Option<BTreeSet<(problem::column::Id, problem::column::Id)>> = None;
        for col_slot in 0..km.num_cols() {
            if col_slot.is_multiple_of(16) {
                clock.record(clock::CounterFamily::Detection, 1);
                if clock.is_frame_expired() {
                    return;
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
            let red_support = edge
                .support
                .and_then(|cid| orig_cid_to_red.get(&cid.slot()).copied());
            if red_support
                .is_some_and(|rc| clique_supports.get(rc.slot()).copied().unwrap_or(false))
            {
                continue;
            }
            if any_merged_rep
                && (merged_reps
                    .get(edge.trigger.column.slot())
                    .copied()
                    .unwrap_or(false)
                    || merged_reps
                        .get(edge.implied.column.slot())
                        .copied()
                        .unwrap_or(false))
            {
                continue;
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
            let imp_is_bin = cols.get(red_imp.slot()).is_some_and(|c| c.binary);
            if !imp_is_bin && matches!(edge.implied.side, domain::Side::Upper) {
                let pairs = vub_pairs.get_or_insert_with(|| {
                    let mut set = BTreeSet::new();
                    for col_slot in 0..km.num_cols() {
                        if let Ok(slot_u32) = u32::try_from(col_slot) {
                            let col_id = problem::column::Id::new(slot_u32);
                            for vub in structure.vubs.entries_of(col_id) {
                                set.insert((vub.variable, vub.binary));
                            }
                        }
                    }
                    set
                });
                if pairs.contains(&(red_imp, red_trig)) {
                    continue;
                }
            }
            let key = (
                red_trig,
                edge.trigger.side,
                edge.trigger.value,
                red_imp,
                edge.implied.side,
                edge.implied.value,
            );
            let seen = seen_imps.get_or_insert_with(|| seed_seen_imps(&structure.implications));
            if seen.insert(key) {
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
        if !matches!(obs.verdict, record::ProbeVerdict::Feasible)
            || (any_merged_rep
                && merged_reps
                    .get(obs.column as usize)
                    .copied()
                    .unwrap_or(false))
        {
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
            if any_merged_rep && merged_reps.get(imp_col as usize).copied().unwrap_or(false) {
                continue;
            }
            let Some(red_imp) = orig_to_red.get(imp_col as usize).copied().flatten() else {
                continue;
            };
            if red_imp == red_trig || !is_non_trivial_literal(cols, red_imp, side, value) {
                continue;
            }
            let key = (red_trig, trigger.side, trigger.value, red_imp, side, value);
            let seen = seen_imps.get_or_insert_with(|| seed_seen_imps(&structure.implications));
            if seen.insert(key) {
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

fn seed_seen_imps(table: &kernel::structure::ImplicationTable) -> BTreeSet<ImplicationKey> {
    table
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
        .collect()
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem, space};
    use milp_model::kernel::{structure, trail};

    use crate::{clique, emit, record, reduce, working};

    #[test]
    fn merged_representative_drops_stale_gubs_implications_and_probe_observations() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_integer(1, 5).expect("x0");
        let x1 = b.add_integer(1, 5).expect("x1");
        let y = b.add_binary().expect("y");
        let z = b.add_binary().expect("z");
        b.add_linear_domain(
            vec![(x0, 1), (x1, 1), (y, 3)],
            domain::Range::AtMost(6),
            tag(0),
        )
        .expect("r0");
        b.add_linear_domain(vec![(y, 1), (z, 1)], domain::Range::Equal(1), tag(1))
            .expect("r1");
        b.objective(vec![(x0, 1), (x1, 1), (y, 2), (z, 1)])
            .expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let root_val = structure::global_validity();
        let mut ca = clique::CliqueAnalysis {
            cliques: structure::CliqueTable::new(),
            gubs: structure::GubTable::new(),
            implications: structure::ImplicationTable::new(),
            modified: false,
            cover: clique::cover_index::CoverIndex::default(),
            scc_settled: None,
        };
        let c_idx = ca.cliques.insert(structure::CliqueRecord {
            members: vec![
                structure::BinaryLiteral::new(y, structure::BinaryPolarity::One),
                structure::BinaryLiteral::new(z, structure::BinaryPolarity::One),
            ],
            sense: structure::CliqueSense::ExactlyOne,
            support: None,
            validity: root_val,
        });
        ca.gubs.insert(structure::GubLink {
            target: x0,
            clique_index: structure::CliqueId::new(c_idx),
            support: None,
            validity: root_val,
        });
        let _ = ca.implications.insert(structure::ImplicationEdge {
            trigger: trail::Literal::lower(y, 1),
            implied: trail::Literal::upper(x0, 2),
            support: None,
            validity: root_val,
        });
        ws.log.probe_observations.push(record::ProbeObservation {
            column: u32::try_from(y.slot()).expect("y"),
            value: 1,
            verdict: record::ProbeVerdict::Feasible,
            implied: vec![(
                u32::try_from(x0.slot()).expect("x0"),
                domain::Side::Upper,
                2,
            )],
        });

        assert!(
            reduce::parallel_cols::merge_parallel_cols(
                &mut ws,
                space::Acceptance::Every,
                None,
                &mut clk,
            )
            .expect("merge")
        );
        assert!(ws.log.probe_observations.is_empty());

        let emitted = emit::emit_reduced(&ws, &prob, Some(&ca), &mut clk).expect("emit");
        // The stale `support: None` GUB link from `ca` must be dropped; any GUB on the reduced
        // model must come strictly from re-extracting the reduced problem (`support: Some(_)`).
        assert!(
            emitted
                .structure
                .gubs
                .links()
                .iter()
                .all(|g| g.support.is_some())
        );
        assert!(
            emitted
                .structure
                .implications
                .edges()
                .iter()
                .all(|e| e.implied.side != domain::Side::Upper || e.implied.value != 2)
        );
    }
}
