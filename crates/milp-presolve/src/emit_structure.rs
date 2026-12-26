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

use super::{clique, pacer, record, working};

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

/// First member, last member, length, and sense bucketing cliques before an exact comparison.
type CliqueKey = (
    kernel::structure::BinaryLiteral,
    kernel::structure::BinaryLiteral,
    usize,
    kernel::structure::CliqueSense,
);

fn clique_key(rec: &kernel::structure::CliqueRecord) -> Option<CliqueKey> {
    let (&first, &last) = (rec.members.first()?, rec.members.last()?);
    Some((first, last, rec.members.len(), rec.sense))
}

/// Index of recorded cliques by exact member list and sense.
#[derive(Default)]
struct CliqueLookup {
    /// Record indices sharing a key, sorted by member list.
    buckets: BTreeMap<CliqueKey, Vec<usize>>,
}

impl CliqueLookup {
    fn from_table(table: &kernel::structure::CliqueTable) -> Self {
        let mut index = Self::default();
        let records = table.records();
        for (idx, rec) in records.iter().enumerate() {
            let Some(key) = clique_key(rec) else {
                continue;
            };
            let bucket = index.buckets.entry(key).or_default();
            match Self::find(bucket, records, &rec.members) {
                Ok(pos) => {
                    if let Some(slot) = bucket.get_mut(pos) {
                        *slot = idx;
                    }
                }
                Err(pos) => bucket.insert(pos, idx),
            }
        }
        index
    }

    fn find(
        bucket: &[usize],
        records: &[kernel::structure::CliqueRecord],
        target: &[kernel::structure::BinaryLiteral],
    ) -> Result<usize, usize> {
        bucket.binary_search_by(|&idx| {
            records.get(idx).map_or(std::cmp::Ordering::Less, |r| {
                r.members.as_slice().cmp(target)
            })
        })
    }

    /// Returns the index of the clique equal to `rec`, inserting `rec` when it is new.
    fn intern(
        &mut self,
        table: &mut kernel::structure::CliqueTable,
        rec: kernel::structure::CliqueRecord,
    ) -> Option<usize> {
        let bucket = self.buckets.entry(clique_key(&rec)?).or_default();
        match Self::find(bucket, table.records(), &rec.members) {
            Ok(pos) => bucket.get(pos).copied(),
            Err(pos) => {
                let inserted = table.insert(rec);
                bucket.insert(pos, inserted);
                Some(inserted)
            }
        }
    }
}

pub(super) struct MergeContext<'a> {
    pub(super) km: &'a kernel::model::Model,
    pub(super) ws: &'a working::Working,
    pub(super) clique_structure: Option<&'a clique::CliqueAnalysis>,
    pub(super) orig_to_red: &'a [Option<problem::column::Id>],
    pub(super) orig_cid_to_red: &'a BTreeMap<usize, problem::constraint::Id>,
}

/// Merges surviving cliques, GUB links, and implications found by clique analysis and probing into
/// `structure`, stopping early when the budget frame expires.
pub(super) fn merge_preserved_structure(
    structure: &mut kernel::structure::Structure,
    ctx: &MergeContext<'_>,
    clock: &mut clock::DetClock,
) {
    if (ctx.clique_structure.is_none() && ctx.ws.log.probe_observations.is_empty())
        || clock.is_frame_expired()
    {
        return;
    }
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

    let mut merger = StructureMerger::new(structure, ctx);
    let completed = ctx
        .clique_structure
        .is_none_or(|ca| merger.merge_analysis(ca, clock));
    if completed {
        merger.merge_probe_observations(clock);
    }
}

/// Merge state remapping original-space structure onto the reduced model. Every merge step returns
/// `false` once the budget frame expires.
struct StructureMerger<'a> {
    structure: &'a mut kernel::structure::Structure,
    ctx: &'a MergeContext<'a>,
    cols: &'a [kernel::model::ColumnSpec],
    /// Columns representing a parallel merge; their domain changed, so old structure is stale.
    merged_reps: Vec<bool>,
    /// Known implications, seeded on first use.
    seen_imps: Option<BTreeSet<ImplicationKey>>,
}

impl<'a> StructureMerger<'a> {
    fn new(structure: &'a mut kernel::structure::Structure, ctx: &'a MergeContext<'a>) -> Self {
        let mut merged_reps = vec![false; ctx.ws.cols.boxes.len()];
        for m in ctx.ws.xform.merges() {
            if let Some(flag) = merged_reps.get_mut(m.rep as usize) {
                *flag = true;
            }
        }
        Self {
            structure,
            ctx,
            cols: ctx.km.columns(),
            merged_reps,
            seen_imps: None,
        }
    }

    /// Maps an original column slot to its reduced column unless it represents a parallel merge.
    fn reduced_col(&self, slot: usize) -> Option<problem::column::Id> {
        if self.merged_reps.get(slot).copied().unwrap_or(false) {
            return None;
        }
        self.ctx.orig_to_red.get(slot).copied().flatten()
    }

    fn reduced_support(
        &self,
        support: Option<problem::constraint::Id>,
    ) -> Option<problem::constraint::Id> {
        support.and_then(|cid| self.ctx.orig_cid_to_red.get(&cid.slot()).copied())
    }

    fn is_binary(&self, col: problem::column::Id) -> bool {
        self.cols.get(col.slot()).is_some_and(|c| c.binary)
    }

    fn merge_analysis(&mut self, ca: &clique::CliqueAnalysis, clock: &mut clock::DetClock) -> bool {
        let Some(clique_map) = self.merge_cliques(ca, clock) else {
            return false;
        };
        self.merge_gubs(ca, &clique_map, clock) && self.merge_implications(ca, clock)
    }

    /// Merges analyzed cliques and returns the reduced index of each, or `None` on expiry.
    fn merge_cliques(
        &mut self,
        ca: &clique::CliqueAnalysis,
        clock: &mut clock::DetClock,
    ) -> Option<Vec<Option<usize>>> {
        let mut index = CliqueLookup::from_table(&self.structure.cliques);
        let mut clique_map = vec![None; ca.cliques.records().len()];
        for (rec, slot) in ca.cliques.records().iter().zip(&mut clique_map) {
            if clock.is_frame_expired() {
                return None;
            }
            clock.record(
                clock::CounterFamily::Detection,
                pacer::scan_units(rec.members.len()),
            );
            if let Some(reduced) = self.reduced_clique(rec) {
                *slot = index.intern(&mut self.structure.cliques, reduced);
            }
        }
        Some(clique_map)
    }

    /// Restricts `rec` to surviving binary members, or `None` when fewer than two remain.
    /// `ExactlyOne` survives only if every dropped member is fixed false.
    fn reduced_clique(
        &self,
        rec: &kernel::structure::CliqueRecord,
    ) -> Option<kernel::structure::CliqueRecord> {
        let mut members = Vec::with_capacity(rec.members.len());
        let mut all_dropped_falsified = true;
        for m in &rec.members {
            if let Some(red_c) = self.reduced_col(m.column.slot())
                && self.is_binary(red_c)
            {
                members.push(kernel::structure::BinaryLiteral {
                    column: red_c,
                    polarity: m.polarity,
                });
            } else if !self.is_falsified(m) {
                all_dropped_falsified = false;
            }
        }
        members.sort();
        members.dedup();
        if members.len() < 2 {
            return None;
        }
        let exact = matches!(rec.sense, kernel::structure::CliqueSense::ExactlyOne);
        Some(kernel::structure::CliqueRecord {
            members,
            sense: if exact && all_dropped_falsified {
                kernel::structure::CliqueSense::ExactlyOne
            } else {
                kernel::structure::CliqueSense::AtMostOne
            },
            support: self.reduced_support(rec.support),
            validity: kernel::structure::global_validity(),
        })
    }

    /// Returns whether `lit` is false at the fixed value of its unmerged column.
    fn is_falsified(&self, lit: &kernel::structure::BinaryLiteral) -> bool {
        let slot = lit.column.slot();
        if self.merged_reps.get(slot).copied().unwrap_or(false) {
            return false;
        }
        u32::try_from(slot)
            .ok()
            .and_then(|s| self.ctx.ws.fixed_value(s))
            .is_some_and(|v| match lit.polarity {
                kernel::structure::BinaryPolarity::One => v == 0,
                kernel::structure::BinaryPolarity::Zero => v == 1,
            })
    }

    fn merge_gubs(
        &mut self,
        ca: &clique::CliqueAnalysis,
        clique_map: &[Option<usize>],
        clock: &mut clock::DetClock,
    ) -> bool {
        let mut seen: BTreeSet<(problem::column::Id, kernel::structure::CliqueId)> = self
            .structure
            .gubs
            .links()
            .iter()
            .map(|link| (link.target, link.clique_index))
            .collect();
        for (l_idx, link) in ca.gubs.links().iter().enumerate() {
            if pacer::tick_expired(l_idx, 8, clock) {
                return false;
            }
            let Some(target) = self.reduced_col(link.target.slot()) else {
                continue;
            };
            let Some(clique) = clique_map.get(link.clique_index.slot()).copied().flatten() else {
                continue;
            };
            let clique_index = kernel::structure::CliqueId::new(clique);
            if seen.insert((target, clique_index)) {
                let support = self.reduced_support(link.support);
                self.structure.gubs.insert(kernel::structure::GubLink {
                    target,
                    clique_index,
                    support,
                    validity: kernel::structure::global_validity(),
                });
            }
        }
        true
    }

    /// Merges analyzed implications not already expressed by a clique or variable upper bound.
    fn merge_implications(
        &mut self,
        ca: &clique::CliqueAnalysis,
        clock: &mut clock::DetClock,
    ) -> bool {
        let clique_supports = self.clique_supports();
        for col_slot in 0..self.ctx.km.num_cols() {
            if pacer::tick_expired(col_slot, 16, clock) {
                return false;
            }
        }
        let mut vub_pairs: Option<BTreeSet<(problem::column::Id, problem::column::Id)>> = None;
        for (e_idx, edge) in ca.implications.edges().iter().enumerate() {
            if pacer::tick_expired(e_idx, 8, clock) {
                return false;
            }
            let support = self.reduced_support(edge.support);
            if support.is_some_and(|rc| clique_supports.get(rc.slot()).copied().unwrap_or(false)) {
                continue;
            }
            let (Some(trig), Some(imp)) = (
                self.reduced_col(edge.trigger.column.slot()),
                self.reduced_col(edge.implied.column.slot()),
            ) else {
                continue;
            };
            let (side, value) = (edge.implied.side, edge.implied.value);
            if trig == imp
                || !self.is_binary(trig)
                || !is_non_trivial_literal(self.cols, imp, side, value)
            {
                continue;
            }
            if !self.is_binary(imp)
                && matches!(side, domain::Side::Upper)
                && vub_pairs
                    .get_or_insert_with(|| self.vub_pairs())
                    .contains(&(imp, trig))
            {
                continue;
            }
            self.insert_implication(
                kernel::trail::Literal::new(trig, edge.trigger.side, edge.trigger.value),
                kernel::trail::Literal::new(imp, side, value),
                support,
            );
        }
        true
    }

    /// Flags reduced constraints already supporting a clique.
    fn clique_supports(&self) -> Vec<bool> {
        let mut supports: Vec<bool> = Vec::new();
        for cid in self
            .structure
            .cliques
            .records()
            .iter()
            .filter_map(|rec| rec.support)
        {
            if cid.slot() >= supports.len()
                && let Some(len) = cid.slot().checked_add(1)
            {
                supports.resize(len, false);
            }
            if let Some(flag) = supports.get_mut(cid.slot()) {
                *flag = true;
            }
        }
        supports
    }

    /// Collects every `(variable, binary)` pair already linked by a variable upper bound.
    fn vub_pairs(&self) -> BTreeSet<(problem::column::Id, problem::column::Id)> {
        (0..self.ctx.km.num_cols())
            .filter_map(|slot| u32::try_from(slot).ok())
            .flat_map(|slot| {
                self.structure
                    .vubs
                    .entries_of(problem::column::Id::new(slot))
            })
            .map(|vub| (vub.variable, vub.binary))
            .collect()
    }

    fn insert_implication(
        &mut self,
        trigger: kernel::trail::Literal,
        implied: kernel::trail::Literal,
        support: Option<problem::constraint::Id>,
    ) {
        let key = (
            trigger.column,
            trigger.side,
            trigger.value,
            implied.column,
            implied.side,
            implied.value,
        );
        let table = &mut self.structure.implications;
        let seen = self.seen_imps.get_or_insert_with(|| seed_seen_imps(table));
        if seen.insert(key) {
            let _ = table.insert(kernel::structure::ImplicationEdge {
                trigger,
                implied,
                support,
                validity: kernel::structure::global_validity(),
            });
        }
    }

    /// Merges bounds implied by feasible probes as implications of the probed literal.
    fn merge_probe_observations(&mut self, clock: &mut clock::DetClock) {
        let ws = self.ctx.ws;
        let mut imp_scan = 0_usize;
        for obs in &ws.log.probe_observations {
            if clock.is_frame_expired() {
                return;
            }
            if !matches!(obs.verdict, record::ProbeVerdict::Feasible) {
                continue;
            }
            let Some(trig) = self.reduced_col(obs.column as usize) else {
                continue;
            };
            if !self.is_binary(trig) {
                continue;
            }
            let trigger = match obs.value {
                0 => kernel::trail::Literal::upper(trig, 0),
                1 => kernel::trail::Literal::lower(trig, 1),
                _ => continue,
            };
            for &(imp_col, side, value) in &obs.implied {
                imp_scan = imp_scan.saturating_add(1);
                if pacer::tick_expired(imp_scan, 8, clock) {
                    return;
                }
                let Some(imp) = self.reduced_col(imp_col as usize) else {
                    continue;
                };
                if imp == trig || !is_non_trivial_literal(self.cols, imp, side, value) {
                    continue;
                }
                let implied = kernel::trail::Literal::new(imp, side, value);
                self.insert_implication(trigger, implied, None);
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
