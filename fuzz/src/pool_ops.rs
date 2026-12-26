//! Model-checked operation sequences over [`pool::CutPool`].
//!
//! A naive map tracks what every operation must do, down to eviction order; after each operation
//! the pool's public view must match it. A second pool stands in for a worker's local copy and
//! drifts through its own operations between synchronizations.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::{column, objective};
use milp_core::row_origin;
use milp_core::space::{node, validity};
use milp_cuts::pool;
use milp_model::kernel::{cut, cut_proof, structure};

/// Longest operation sequence decoded from one input.
const MAX_OPS: usize = 256;
/// Columns read by the generated cuts.
const COLUMNS: usize = 6;
/// Smallest violation that counts as a probe hit.
const MIN_VIOLATION: f64 = 1e-4;
/// Term sets of the generated cuts; cuts sharing one share a digest bucket.
const SHAPES: [&[(u32, i64)]; 7] = [
    &[(0, 1)],
    &[(1, 1)],
    &[(0, 1), (1, 1)],
    &[(0, 1), (1, -1)],
    // Repeated and unsorted columns, merged on construction.
    &[(3, 1), (2, 1), (0, 1), (3, 2)],
    &[(0, 1), (1, 1), (2, 1), (3, 1)],
    // More than four terms cost a scan two operations.
    &[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1)],
];

type Check = Result<(), String>;

fn ensure(holds: bool, message: impl FnOnce() -> String) -> Check {
    if holds { Ok(()) } else { Err(message()) }
}

/// What the pool must know about one live slot.
#[derive(Clone, Debug)]
struct Entry {
    cut: cut::Cut,
    generation: u64,
    age: u32,
    activations: u32,
    sticky: bool,
    active: bool,
    accepted: bool,
}

impl Entry {
    fn reusable(&self) -> bool {
        self.sticky || self.activations >= 2
    }

    fn scan_ops(&self) -> u64 {
        u64::try_from(self.cut.support().div_ceil(4).max(1)).unwrap_or(u64::MAX)
    }
}

/// Arguments of one dormant probe.
struct Probe<'a> {
    point: [f64; COLUMNS],
    lineage: Option<&'a node::Lineage>,
    max_hits: usize,
    max_ops: u64,
}

/// Reference model with the counters the pool must reproduce.
#[derive(Debug, Default)]
struct Model {
    live: BTreeMap<u32, Entry>,
    capacity: usize,
    newest_generation: u64,
    accepted_total: u64,
}

impl Model {
    fn stamped(&self, slot: u32) -> Option<row_origin::StampedPoolRef> {
        let entry = self.live.get(&slot)?;
        Some(row_origin::StampedPoolRef::new(
            pool::pool_row_ref(slot),
            entry.generation,
        ))
    }

    fn total_nnz(&self) -> usize {
        self.live.values().map(|e| e.cut.support()).sum()
    }

    /// Checks that `stamped` was never issued before, and records it as issued.
    fn issue(&mut self, stamped: row_origin::StampedPoolRef) -> Check {
        ensure(stamped.generation > self.newest_generation, || {
            format!(
                "{stamped} reuses a generation at or below {}",
                self.newest_generation
            )
        })?;
        self.newest_generation = stamped.generation;
        Ok(())
    }

    /// Slot that a full pool evicts first: dormant before active, then oldest, then lowest.
    fn eviction_order(&self) -> Vec<u32> {
        let mut order: Vec<_> = self
            .live
            .iter()
            .filter(|(_, e)| !e.sticky)
            .map(|(&slot, e)| (e.active, std::cmp::Reverse(e.age), slot))
            .collect();
        order.sort_unstable();
        order.into_iter().map(|(_, _, slot)| slot).collect()
    }

    /// Ages the slots `selects` picks and removes the expired ones, returning how many left.
    fn age(&mut self, max_age: u32, selects: impl Fn(&Entry) -> bool) -> usize {
        let before = self.live.len();
        for entry in self.live.values_mut() {
            if selects(entry) && !entry.sticky {
                entry.age += 1;
            }
        }
        self.live
            .retain(|_, e| e.sticky || !selects(e) || e.age <= max_age);
        before - self.live.len()
    }
}

fn slot_of(row_ref: row_origin::RowRef) -> Result<u32, String> {
    match row_ref {
        row_origin::RowRef::Pool(pool_ref) => Ok(pool_ref.get()),
        other => Err(format!("{other} is not a pool row")),
    }
}

/// Decoded operand stream plus the fixed tree every probe and cut refers to.
struct Script<'a> {
    bytes: crate::harness::ByteUnstructured<'a>,
    /// Path of two nodes, so a third one is off the path.
    lineage: node::Lineage,
}

impl Script<'_> {
    fn below(&mut self, bound: u8) -> u8 {
        self.bytes.next_u8() % bound.max(1)
    }

    fn slot(&mut self) -> u32 {
        // Reaches past the largest pool, so dead and unknown slots are addressed too.
        u32::from(self.below(18))
    }

    fn cut(&mut self) -> Result<cut::Cut, String> {
        let shape = usize::from(self.below(7));
        let scope = self.below(8);
        let upper = i64::from(scope >> 1);
        let region = match self.below(6) {
            tag @ 1..=3 => validity::Validity::below(node::NodeId::new(0, u64::from(tag))),
            _ => structure::global_validity(),
        };
        let family = cut::SeparatorSlot::ALL
            .get(usize::from(scope))
            .copied()
            .unwrap_or(cut::SeparatorSlot::Mir);
        let terms = SHAPES
            .get(shape)
            .into_iter()
            .flat_map(|terms| terms.iter())
            .map(|&(col, coeff)| (column::Id::new(col), coeff))
            .collect();
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(region, false),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        cut::Cut::new(family, terms, upper, proof).ok_or_else(|| "cut rejected".to_owned())
    }

    fn point(&mut self) -> [f64; COLUMNS] {
        let packed = u16::from_le_bytes([self.bytes.next_u8(), self.bytes.next_u8()]);
        std::array::from_fn(|col| f64::from((packed >> (2 * col)) & 3))
    }
}

/// Decodes a pool capacity and an operation sequence, and runs it against the reference model.
pub fn check_cut_pool_ops(data: &[u8]) -> Result<(), crate::harness::FuzzFailure> {
    run(data).map(|_| ()).map_err(crate::harness::FuzzFailure::Pool)
}

/// Operations executed by one input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Coverage {
    ops: usize,
    /// Dormant hits returned by probes.
    hits: usize,
    /// Worker rows forgotten because their slot moved on to a newer generation.
    stale_rows: usize,
}

fn run(data: &[u8]) -> Result<Coverage, String> {
    let mut script = Script {
        bytes: crate::harness::ByteUnstructured::new(data),
        lineage: node::Lineage::root(node::NodeId::new(0, 1)).child(node::NodeId::new(0, 2)),
    };
    let capacity = usize::from(script.below(16)) + 1;
    let mut rig = Rig {
        shared: pool::CutPool::with_capacity(capacity),
        local: pool::CutPool::with_capacity(capacity),
        worker: Vec::new(),
        model: Model {
            capacity,
            ..Model::default()
        },
        coverage: Coverage::default(),
    };
    while !script.bytes.data.is_empty() && rig.coverage.ops < MAX_OPS {
        let code = script.bytes.next_u8();
        let at = rig.coverage.ops;
        rig.step(code, &mut script)
            .and_then(|()| rig.check_view())
            .map_err(|err| format!("op {at} (code {}): {err}", code % 32))?;
        rig.coverage.ops += 1;
    }
    rig.sync_local()?;

    Ok(rig.coverage)
}

/// Shared pool under test with its worker-side copies and reference model.
struct Rig {
    shared: pool::CutPool,
    local: pool::CutPool,
    worker: Vec<pool::WorkerCutRecord>,
    model: Model,
    coverage: Coverage,
}

impl Rig {
    fn step(&mut self, code: u8, script: &mut Script<'_>) -> Check {
        match code % 32 {
            0..=6 => {
                let cut = script.cut()?;
                self.insert(cut, true)
            }
            7..=10 => {
                let cut = script.cut()?;
                self.insert(cut, false)
            }
            11..=14 => {
                let slot = script.slot();
                self.shared.mark_active(pool::pool_row_ref(slot));
                if let Some(entry) = self.model.live.get_mut(&slot) {
                    entry.active = true;
                    entry.accepted = true;
                    entry.age = 0;
                    entry.activations += 1;
                }
                Ok(())
            }
            15 | 16 => {
                let slot = script.slot();
                self.shared.mark_dormant(pool::pool_row_ref(slot));
                if let Some(entry) = self.model.live.get_mut(&slot) {
                    entry.active = false;
                }
                Ok(())
            }
            17 => {
                let slot = script.slot();
                self.shared.mark_sticky(pool::pool_row_ref(slot));
                if let Some(entry) = self.model.live.get_mut(&slot) {
                    entry.sticky = true;
                }
                Ok(())
            }
            18 => self.age(script),
            19 => self.purge(script),
            20 => {
                let slot = script.slot();
                let cut = script.cut()?;
                self.update(slot, cut)
            }
            21 => {
                let slot = script.slot();
                let removed = self.shared.remove(pool::pool_row_ref(slot));
                let expected = self.model.live.remove(&slot).map(|e| e.cut);
                ensure(removed == expected, || {
                    format!("remove({slot}) returned {removed:?}, expected {expected:?}")
                })
            }
            22..=25 => self.probe(script),
            26 => self.sync_local(),
            27 | 28 => self.drift(script),
            29 | 30 => self.sync_worker(script),
            _ if script.below(4) == 0 => {
                self.shared.clear();
                self.model.live.clear();
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn insert(&mut self, cut: cut::Cut, accepted: bool) -> Check {
        let stamped = if accepted {
            self.shared.insert(cut.clone())
        } else {
            self.shared.insert_dormant(cut.clone())
        };
        // Equal inequalities share a slot, whichever family derived them. In-place updates can
        // still leave twins behind, any of which answers for the duplicate.
        let twins: Vec<u32> = self
            .model
            .live
            .iter()
            .filter(|(_, e)| {
                e.cut.terms() == cut.terms()
                    && e.cut.upper() == cut.upper()
                    && e.cut.validity() == cut.validity()
            })
            .map(|(&slot, _)| slot)
            .collect();
        if !twins.is_empty() {
            let twin = twins
                .iter()
                .copied()
                .find(|&slot| stamped.is_some() && stamped == self.model.stamped(slot));
            let slot =
                twin.ok_or_else(|| format!("duplicate of {twins:?} returned {stamped:?}"))?;
            if let Some(entry) = self.model.live.get_mut(&slot) {
                entry.age = 0;
                if accepted && !entry.accepted {
                    entry.accepted = true;
                    self.model.accepted_total += 1;
                }
            }
            return Ok(());
        }
        if self.model.live.len() >= self.model.capacity {
            let Some(&victim) = self.model.eviction_order().first() else {
                return ensure(stamped.is_none(), || {
                    format!("a pool full of sticky cuts issued {stamped:?}")
                });
            };
            self.model.live.remove(&victim);
        }
        let stamped = stamped.ok_or("insert failed with room to spare")?;
        let slot = slot_of(stamped.row_ref)?;
        self.model.issue(stamped)?;
        self.model.accepted_total += u64::from(accepted);
        let entry = Entry {
            cut,
            generation: stamped.generation,
            age: 0,
            activations: 1,
            sticky: false,
            active: false,
            accepted,
        };
        ensure(self.model.live.insert(slot, entry).is_none(), || {
            format!("insert overwrote live slot {slot}")
        })
    }

    fn update(&mut self, slot: u32, cut: cut::Cut) -> Check {
        let stamped = self
            .shared
            .update_in_place(pool::pool_row_ref(slot), cut.clone());
        let Some(stamped) = stamped else {
            return ensure(!self.model.live.contains_key(&slot), || {
                format!("update of live slot {slot} was refused")
            });
        };
        self.model.issue(stamped)?;
        let entry = self
            .model
            .live
            .get_mut(&slot)
            .ok_or_else(|| format!("update revived dead slot {slot}"))?;
        entry.cut = cut;
        entry.generation = stamped.generation;
        entry.age = 0;
        Ok(())
    }

    fn age(&mut self, script: &mut Script<'_>) -> Check {
        let max_age = u32::from(script.below(4));
        let (removed, expected) = if script.below(2) == 0 {
            (
                self.shared.age_and_purge(max_age, |_| true),
                self.model.age(max_age, |_| true),
            )
        } else {
            (
                self.shared.age_and_purge_reusable(max_age),
                self.model.age(max_age, |e| e.active || e.reusable()),
            )
        };
        ensure(removed == expected, || {
            format!("aging removed {removed}, expected {expected}")
        })
    }

    fn purge(&mut self, script: &mut Script<'_>) -> Check {
        let amount = usize::from(script.below(12));
        if script.below(2) == 0 {
            let removed = self.shared.purge_oldest(amount);
            let victims = self.model.eviction_order();
            for slot in victims.iter().take(amount) {
                self.model.live.remove(slot);
            }
            return ensure(removed == amount.min(victims.len()), || {
                format!("purge of {amount} removed {removed}")
            });
        }
        let point = script.point();
        let protected = script.slot();
        self.shared.purge_dormant_to_nnz_cap(
            amount,
            Some(&point),
            &BTreeSet::from([pool::pool_row_ref(protected)]),
        );
        let mut victims: Vec<_> = self
            .model
            .live
            .iter()
            .filter(|(slot, e)| !e.active && !e.sticky && **slot != protected)
            .map(|(&slot, e)| (e.cut.efficacy(&point), std::cmp::Reverse(e.age), slot))
            .collect();
        victims.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| (a.1, a.2).cmp(&(b.1, b.2)))
        });
        for (_, _, slot) in victims {
            if self.model.total_nnz() <= amount {
                break;
            }
            self.model.live.remove(&slot);
        }
        Ok(())
    }

    fn probe(&mut self, script: &mut Script<'_>) -> Check {
        let point = script.point();
        let limits = script.bytes.next_u8();
        let lineage = (limits & 1 == 1).then_some(&script.lineage);
        let probe = Probe {
            point,
            lineage,
            max_hits: usize::from((limits >> 1) & 7),
            max_ops: u64::from(limits >> 4),
        };
        self.check_probe(&probe)?;

        // Wherever earlier probes left the cursor, enough budget reaches every candidate.
        self.check_probe(&Probe {
            max_hits: usize::MAX,
            max_ops: u64::MAX,
            ..probe
        })?;

        // Every probe resumes where the last one stopped, and a subtree probe owes a quarter of its
        // budget to the never-selected cuts, so four laps of one-op probes reach every candidate.
        for lineage in [None, Some(&script.lineage)] {
            let eligible = self.hits(&point, lineage);
            let mut rotating = self.shared.clone();
            let mut seen = BTreeSet::new();
            for _ in 0..rotating.dormant_len().saturating_mul(4) {
                let (hits, _) = rotating.probe_violated_budgeted(
                    &point,
                    objective::LevelId::new(0),
                    lineage,
                    MIN_VIOLATION,
                    usize::MAX,
                    1,
                );
                seen.extend(hits);
            }
            ensure(eligible.iter().all(|hit| seen.contains(hit)), || {
                format!("one-op probes under {lineage:?} saw {seen:?} of {eligible:?}")
            })?;
        }
        Ok(())
    }

    /// Violated dormant cuts a probe with unlimited budget must return, best first.
    fn hits(
        &self,
        point: &[f64; COLUMNS],
        lineage: Option<&node::Lineage>,
    ) -> Vec<row_origin::StampedPoolRef> {
        let mut hits: Vec<_> = self
            .model
            .live
            .iter()
            .filter(|(_, e)| !e.active && (e.reusable() || lineage.is_some()))
            .filter(|(_, e)| {
                structure::is_valid_at(e.cut.validity(), objective::LevelId::new(0), lineage)
                    && e.cut.activity(point) - e.cut.upper() as f64 >= MIN_VIOLATION
            })
            .filter_map(|(&slot, e)| Some((e.cut.efficacy(point), self.model.stamped(slot)?)))
            .collect();
        hits.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        hits.into_iter().map(|(_, stamped)| stamped).collect()
    }

    fn check_probe(&mut self, probe: &Probe<'_>) -> Check {
        let (hits, ops) = self.shared.probe_violated_budgeted(
            &probe.point,
            objective::LevelId::new(0),
            probe.lineage,
            MIN_VIOLATION,
            probe.max_hits,
            probe.max_ops,
        );
        self.coverage.hits += hits.len();
        let all = self.hits(&probe.point, probe.lineage);
        let scannable = || {
            self.model
                .live
                .values()
                .filter(|e| !e.active && (e.reusable() || probe.lineage.is_some()))
                .map(Entry::scan_ops)
        };
        let full_cost: u64 = scannable().sum();
        let longest = scannable().max().unwrap_or(0);
        ensure(
            ops <= full_cost && ops < probe.max_ops.max(1).saturating_add(longest.max(1)),
            || format!("probe of {} ops spent {ops} of {full_cost}", probe.max_ops),
        )?;
        ensure(hits.len() <= probe.max_hits, || {
            format!("{} hits past {}", hits.len(), probe.max_hits)
        })?;
        if probe.max_ops >= full_cost {
            let expected = all.get(..probe.max_hits.min(all.len())).unwrap_or(&all);
            return ensure(hits == expected, || {
                format!("full probe found {hits:?}, expected {expected:?}")
            });
        }
        // Strictly increasing rank means live, current, eligible, ordered, and free of repeats.
        let ranks: Option<Vec<usize>> = hits
            .iter()
            .map(|hit| all.iter().position(|known| known == hit))
            .collect();
        ensure(ranks.is_some_and(|r| r.is_sorted_by(|a, b| a < b)), || {
            format!("partial probe returned {hits:?}, eligible {all:?}")
        })
    }

    /// Mutates only the worker's pool, so the next synchronization starts from a stale copy.
    fn drift(&mut self, script: &mut Script<'_>) -> Check {
        let row_ref = pool::pool_row_ref(script.slot());
        match script.below(8) {
            0 => self.local.mark_active(row_ref),
            1 => self.local.mark_dormant(row_ref),
            2 => self.local.mark_sticky(row_ref),
            3 => {
                let _ = self.local.remove(row_ref);
            }
            4 => {
                let _ = self.local.update_in_place(row_ref, script.cut()?);
            }
            5 => {
                let _ = self.local.age_and_purge(1, |_| true);
            }
            6 => {
                let _ = self.local.probe_violated_budgeted(
                    &script.point(),
                    objective::LevelId::new(0),
                    Some(&script.lineage),
                    MIN_VIOLATION,
                    4,
                    2,
                );
            }
            _ => {
                let _ = self.local.insert(script.cut()?);
            }
        }
        Ok(())
    }

    fn sync_local(&mut self) -> Check {
        let kept = private_state(&self.local).1;
        self.local.sync_from(&self.shared);
        let (local, cursors) = private_state(&self.local);
        let (shared, _) = private_state(&self.shared);
        ensure(local == shared, || {
            format!("synchronized copy differs:\n{local}\n{shared}")
        })?;
        ensure(cursors == kept, || {
            format!("synchronization moved the cursors from {kept} to {cursors}")
        })
    }

    fn sync_worker(&mut self, script: &mut Script<'_>) -> Check {
        let shape = script.bytes.next_u8();
        let lineage = (shape & 1 == 1).then_some(&script.lineage);
        let mut desired = self
            .shared
            .valid_stamped_refs(objective::LevelId::new(0), lineage);
        let expected: Vec<_> = self
            .model
            .live
            .iter()
            .filter(|(_, e)| {
                e.accepted
                    && structure::is_valid_at(e.cut.validity(), objective::LevelId::new(0), lineage)
            })
            .filter_map(|(&slot, _)| self.model.stamped(slot))
            .collect();
        ensure(desired == expected, || {
            format!("valid refs {desired:?}, expected {expected:?}")
        })?;
        // Workers may load any subset, in any order.
        if shape & 2 == 2 {
            desired.reverse();
        }
        if shape & 4 == 4 {
            desired.truncate(usize::from(shape >> 5));
        }

        let before = std::mem::take(&mut self.worker);
        self.worker.clone_from(&before);
        let delta = self.shared.sync_worker_delta(&mut self.worker, &desired);
        for record in &before {
            let kept = self.worker.contains(record);
            let wanted = desired.contains(&record.stamped);
            let forgotten = delta.forgotten.contains(&record.stamped);
            ensure(kept == wanted && forgotten != wanted, || {
                format!("{record:?}: wanted {wanted}, kept {kept}, forgotten {forgotten}")
            })?;
            let slot = slot_of(record.stamped.row_ref)?;
            let stale = self.model.stamped(slot) != Some(record.stamped);
            ensure(!stale || forgotten, || {
                format!("stale {} survived", record.stamped)
            })?;
            self.coverage.stale_rows += usize::from(stale && self.model.live.contains_key(&slot));
        }
        let known = |stamped: &row_origin::StampedPoolRef| {
            before.iter().any(|record| record.stamped == *stamped)
        };
        let added: Vec<_> = desired.iter().copied().filter(|s| !known(s)).collect();
        ensure(delta.added == added, || {
            format!("added {:?}, expected {added:?}", delta.added)
        })?;
        ensure(
            self.worker.len() == desired.len()
                && delta.forgotten.len() + self.worker.len() == before.len() + added.len(),
            || format!("worker holds {:?} for {desired:?}", self.worker),
        )?;
        let mismatch = before.iter().any(|record| {
            desired.iter().any(|want| {
                want.row_ref == record.stamped.row_ref
                    && want.generation != record.stamped.generation
            })
        });
        ensure(delta.generation_mismatch_detected == mismatch, || {
            format!("generation mismatch reported {}", !mismatch)
        })?;
        if let Some(record) = self.worker.get_mut(usize::from(shape >> 4)) {
            record.deactivated = !record.deactivated;
        }
        Ok(())
    }

    /// Compares everything the pool exposes with the model.
    fn check_view(&self) -> Check {
        let (shared, model) = (&self.shared, &self.model);
        let count = |keep: &dyn Fn(&Entry) -> bool| model.live.values().filter(|e| keep(e)).count();
        let nnz = |active: bool| -> usize {
            model
                .live
                .values()
                .filter(|e| e.active == active)
                .map(|e| e.cut.support())
                .sum()
        };
        let sizes = [
            shared.len(),
            shared.active_len(),
            shared.dormant_len(),
            shared.reusable_dormant_len(),
            shared.active_nnz(),
            shared.dormant_nnz(),
        ];
        let expected = [
            model.live.len(),
            count(&|e| e.active),
            count(&|e| !e.active),
            count(&|e| !e.active && e.reusable()),
            nnz(true),
            nnz(false),
        ];
        ensure(sizes == expected, || {
            format!("sizes {sizes:?}, expected {expected:?}")
        })?;
        ensure(model.live.len() <= model.capacity, || {
            format!("{} cuts past capacity", model.live.len())
        })?;
        ensure(
            shared.current_generation() > model.newest_generation,
            || format!("next generation fell to {}", shared.current_generation()),
        )?;
        ensure(shared.total_accepted() == model.accepted_total, || {
            format!(
                "{} accepted, expected {}",
                shared.total_accepted(),
                model.accepted_total
            )
        })?;

        let mut live = model.live.iter();
        for entry in shared.iter() {
            let (&slot, twin) = live.next().ok_or("the pool holds an unknown cut")?;
            let state = if twin.active {
                pool::PoolEntryState::ActiveInLp
            } else {
                pool::PoolEntryState::Dormant
            };
            let same = Some(row_origin::StampedPoolRef::new(
                entry.row_ref(),
                entry.generation(),
            )) == model.stamped(slot)
                && *entry.cut() == twin.cut
                && entry.age() == twin.age
                && entry.activations() == twin.activations
                && entry.is_sticky() == twin.sticky
                && entry.state() == state;
            ensure(same, || {
                format!("slot {slot} holds {entry:?}, expected {twin:?}")
            })?;
        }

        same_slots("active", shared.active_iter(), model, |e| e.active)?;
        same_slots("dormant", shared.dormant_iter(), model, |e| !e.active)?;
        let digests: BTreeSet<u64> = model.live.values().map(|e| e.cut.hash().digest).collect();
        for digest in digests {
            let bucket = shared.entries_with_digest(digest);
            same_slots("digest", bucket, model, |e| e.cut.hash().digest == digest)?;
            let bucket = shared.active_entries_with_digest(digest);
            same_slots("active digest", bucket, model, |e| {
                e.active && e.cut.hash().digest == digest
            })?;
        }
        Ok(())
    }
}

/// Every private field of `pool` spelled out by its debug output, with the probe cursors, which
/// each copy keeps for itself, split off.
fn private_state(pool: &pool::CutPool) -> (String, String) {
    let text = format!("{pool:?}");
    let Some((head, rest)) = text.split_once("probe_cursors: ") else {
        return (text, String::new());
    };
    let (cursors, tail) = rest.split_once(", active_nnz: ").unwrap_or((rest, ""));

    (format!("{head}{tail}"), cursors.to_owned())
}

/// Checks that `entries` lists exactly the live slots `selects` picks, each once.
fn same_slots<'a>(
    list: &str,
    entries: impl Iterator<Item = &'a pool::PoolEntry>,
    model: &Model,
    selects: impl Fn(&Entry) -> bool,
) -> Check {
    let mut listed = entries
        .map(|e| slot_of(e.row_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    listed.sort_unstable();
    let expected = model
        .live
        .iter()
        .filter(|(_, e)| selects(e))
        .map(|(&slot, _)| slot);
    ensure(listed.iter().copied().eq(expected), || {
        format!("{list} index lists {listed:?}")
    })
}

#[cfg(test)]
mod tests {
    use crate::SplitMix64;

    #[test]
    fn random_sequences_match_the_model_and_reach_every_path() {
        let mut rng = SplitMix64::new(0x0C07_9001_0F5E_7001);
        let mut total = super::Coverage::default();
        for case in 0..4_000 {
            let mut bytes = vec![0_u8; rng.range_usize(0, 512)];
            rng.fill_bytes(&mut bytes);
            match super::run(&bytes) {
                Ok(seen) => {
                    total.ops += seen.ops;
                    total.hits += seen.hits;
                    total.stale_rows += seen.stale_rows;
                }
                Err(err) => assert!(err.is_empty(), "case {case}: {err}"),
            }
        }
        assert!(
            total.ops > 100_000 && total.hits > 10_000 && total.stale_rows > 100,
            "{total:?}"
        );
    }

    #[test]
    fn degenerate_inputs_are_accepted() {
        for data in [&[][..], &[0], &[15, 0], &[255; 700]] {
            assert_eq!(super::check_cut_pool_ops(data), Ok(()));
        }
    }
}
