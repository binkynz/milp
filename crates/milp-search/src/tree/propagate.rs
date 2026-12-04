//! Per-node clique and implication propagation over the level's structural store.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use milp_core::control::{tally, work};
use milp_core::invariant;
use milp_core::lp::structure::{clique, implication, store};
use milp_core::lp::{self, column, domain, propagation};
use milp_core::model::level;
use milp_core::space::{self, hold, record, shared, validity};

use crate::tree::{context, lowered};

/// Settings controlling per-node clique and implication propagation over the level store.
///
/// Both propagators default to [`Switch::Off`]; when both are off no structural store is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether binary implications deduced from two-column rows are swept at nodes.
    pub implications: Switch,
    /// Whether cliques (at-most-one binary groups) are swept at nodes.
    pub cliques: Switch,
    /// Whether the structural store covers only cross-level boxes or also level-root boxes.
    pub level: Mode,
    /// Maximum members or records scanned per node sweep of each propagator.
    pub sweep: u64,
    /// When the structural store is built for a level.
    pub build: Build,
}

impl Settings {
    /// Returns `true` when at least one stored propagator is enabled.
    pub fn on(&self) -> bool {
        self.implications == Switch::On || self.cliques == Switch::On
    }
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            implications: Switch::Off,
            cliques: Switch::Off,
            level: Mode::AllLevels,
            sweep: 65_536,
            build: Build::Begin,
        }
    }
}

/// When a level's clique and implication store is built from the problem rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Build {
    /// Build the store immediately when the level begins.
    #[default]
    Begin,
    /// Defer building the store until the level's tree opens with an unsettled node.
    Tree,
    /// Defer building the store until the level's tree has processed at least this many nodes and
    /// remains open.
    After(u32),
}

impl Build {
    pub(crate) fn tree_threshold(self) -> Option<u64> {
        match self {
            Build::Begin => None,
            Build::Tree => Some(0),
            Build::After(nodes) => Some(u64::from(nodes)),
        }
    }
}

/// Scope of variable boxes read when building the structural propagation store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Build only from boxes valid across all remaining levels.
    #[default]
    AllLevels,
    /// Additionally extract records valid over the active level's root boxes once its tree opens.
    Level,
}

/// On/off toggle for an individual stored propagator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Switch {
    /// Propagator disabled.
    #[default]
    Off,
    /// Propagator enabled.
    On,
}

/// Outcome of running incremental stored clique and implication propagation at a node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Node domain remains non-empty after stored propagation.
    Open {
        /// Tightened column domain.
        domain: domain::Domain,
        /// Columns tightened by stored records during this call, deduplicated in canonical slot
        /// order.
        changed: Vec<column::Id>,
        /// Whether all enabled stored propagators reached fixpoint without hitting the sweep cap.
        completion: propagation::Completion,
    },
    /// A stored record emptied the node's box.
    Empty,
}

/// Sweeps the level's implication and clique [`store::Store`] at a node after row propagation.
///
/// Any tightening deduced solely from global or level-root boxes is also published to `shared`
/// fixings in the caller's column space.
pub struct Stored<'v, 'c, S, A> {
    lp: &'v mut lp::NodeLp,
    shared: &'v mut S,
    store: &'v store::Store,
    context: context::Context<'c, A>,
}

impl<'v, 'c, S, A> Stored<'v, 'c, S, A>
where
    S: shared::Shared<Witness = A::Witness>,
    A: lowered::Lowered,
{
    /// Creates a stored-propagator runner over `lp`, `shared`, `store`, and `context`.
    pub fn new(
        lp: &'v mut lp::NodeLp,
        shared: &'v mut S,
        store: &'v store::Store,
        context: context::Context<'c, A>,
    ) -> Stored<'v, 'c, S, A> {
        Stored {
            lp,
            shared,
            store,
            context,
        }
    }

    /// Runs enabled implication and clique sweeps over `domain` at `depth`.
    ///
    /// Returns `(Some(tightened_domain), work)` when the node remains open, or `(None, work)` if
    /// a stored record empties the node's box. Returns an invariant error if tightening `lp` fails.
    pub fn run(
        mut self,
        domain: domain::Domain,
        depth: u32,
    ) -> Result<(Option<domain::Domain>, work::Units), invariant::Error> {
        let settings = self.context.settings().propagation.store;
        let level = self.shared.level().id();
        let mut domain = domain;
        let mut work = work::Units::new(0);
        if self.store.is_empty() {
            return Ok((Some(domain), work));
        }

        let sweeps = [(settings.implications, true), (settings.cliques, false)];
        let mut ignored = Vec::new();
        for (switch, implications) in sweeps {
            if switch == Switch::Off {
                continue;
            }
            let deduced = match implications {
                true => implication::Propagator::new(self.store, level, settings.sweep).run(domain),
                false => clique::Propagator::new(self.store, level, settings.sweep).run(domain),
            };
            let (next, spent, _) = self.apply_deduced(deduced, depth, &mut ignored)?;
            work = work.add(spent);
            let Some(next) = next else {
                return Ok((None, work));
            };
            domain = next;
        }
        debug_assert!(
            self.lp.consistent(),
            "the trail holds the engine's boxes after the store is read"
        );

        Ok((Some(domain), work))
    }

    /// Runs incremental changed-column implication and clique fixpoint propagation over `domain`
    /// at `depth`, seeded by `changed` (or all fixed binary columns in `domain` when `None`).
    ///
    /// Returns [`Outcome::Open`] with any tightened columns and completion status, or
    /// [`Outcome::Empty`] when a stored record closes the node. No-ops cleanly when proof
    /// recording (`record::Sink`) is active or both propagators are off.
    pub fn run_changed(
        &mut self,
        domain: domain::Domain,
        changed: Option<&[column::Id]>,
        depth: u32,
    ) -> Result<(Outcome, work::Units), invariant::Error> {
        const MAX_ROUNDS: usize = 4;
        let settings = self.context.settings().propagation.store;
        let level = self.shared.level().id();
        let mut work = work::Units::new(0);
        if !settings.on() || self.store.is_empty() || self.shared.record().sink().is_some() {
            return Ok((
                Outcome::Open {
                    domain,
                    changed: Vec::new(),
                    completion: propagation::Completion::Complete,
                },
                work,
            ));
        }

        let mut domain = domain;
        let mut all_changed: Vec<column::Id> = Vec::new();
        let mut completion = propagation::Completion::Complete;
        let mut imp_seed: Option<Vec<column::Id>> = if settings.implications == Switch::On {
            changed.map(|cols| cols.to_vec())
        } else {
            None
        };
        let mut clq_seed: Option<Vec<column::Id>> = if settings.cliques == Switch::On {
            changed.map(|cols| cols.to_vec())
        } else {
            None
        };

        for round in 0..MAX_ROUNDS {
            let mut round_imp_changed = Vec::new();
            if settings.implications == Switch::On {
                let deduced = implication::Propagator::new(self.store, level, settings.sweep)
                    .run_changed(domain, imp_seed.as_deref());
                let (next, spent, done) =
                    self.apply_deduced(deduced, depth, &mut round_imp_changed)?;
                work = work.add(spent);
                if done == propagation::Completion::Truncated {
                    completion = propagation::Completion::Truncated;
                }
                let Some(next) = next else {
                    return Ok((Outcome::Empty, work));
                };
                domain = next;
                if !round_imp_changed.is_empty() {
                    all_changed.extend_from_slice(&round_imp_changed);
                    if let Some(seed) = clq_seed.as_mut() {
                        seed.extend_from_slice(&round_imp_changed);
                    }
                }
            }

            let mut round_clq_changed = Vec::new();
            if settings.cliques == Switch::On {
                let deduced = clique::Propagator::new(self.store, level, settings.sweep)
                    .run_changed(domain, clq_seed.as_deref());
                let (next, spent, done) =
                    self.apply_deduced(deduced, depth, &mut round_clq_changed)?;
                work = work.add(spent);
                if done == propagation::Completion::Truncated {
                    completion = propagation::Completion::Truncated;
                }
                let Some(next) = next else {
                    return Ok((Outcome::Empty, work));
                };
                domain = next;
                if !round_clq_changed.is_empty() {
                    all_changed.extend_from_slice(&round_clq_changed);
                }
            }

            if round_clq_changed.is_empty() || settings.implications == Switch::Off {
                break;
            }
            if round + 1 == MAX_ROUNDS {
                completion = propagation::Completion::Truncated;
                break;
            }
            imp_seed = Some(round_clq_changed);
            clq_seed = Some(Vec::new());
        }

        if all_changed.len() > 1 {
            all_changed.sort_unstable_by_key(|col| col.slot());
            all_changed.dedup();
        }
        debug_assert!(
            self.lp.consistent(),
            "the trail holds the engine's boxes after the store is read"
        );

        Ok((
            Outcome::Open {
                domain,
                changed: all_changed,
                completion,
            },
            work,
        ))
    }

    fn apply_deduced(
        &mut self,
        deduced: store::Deduced,
        depth: u32,
        changed: &mut Vec<column::Id>,
    ) -> Result<(Option<domain::Domain>, work::Units, propagation::Completion), invariant::Error>
    {
        let settings = self.context.settings().propagation.store;
        let weights = self.context.weights();
        let given: usize = deduced
            .readings()
            .iter()
            .map(|reading| reading.changes().len())
            .sum();
        self.shared
            .count(tally::Tally::store(deduced.touched(), given as u64));
        let work = weights.propagation(deduced.touched());
        let completion = match deduced.touched() >= settings.sweep {
            true => propagation::Completion::Truncated,
            false => propagation::Completion::Complete,
        };
        for reading in deduced.readings() {
            debug_assert!(
                self.replays(reading),
                "every stored record's reading re-derives from its row over the node's boxes"
            );
            let arrival = self
                .lp
                .tighten(reading.changes(), reading.reason(), depth)?;
            if arrival == lp::Arrival::Empty {
                self.closed(record::Site::BoxEmpty, depth);
                return Ok((None, work, completion));
            }
            for bound_change in reading.changes() {
                changed.push(bound_change.column());
            }
            self.share(reading);
        }
        match deduced {
            store::Deduced::Tightened { domain, .. } => Ok((Some(domain), work, completion)),
            store::Deduced::Empty { .. } => {
                self.closed(record::Site::StoreEmpty, depth);
                Ok((None, work, completion))
            }
        }
    }

    // A reading whose bounds hold over the whole tree is fixed in the shared state, in the
    // caller's columns, once: for every level when its record and the bounds it read are of
    // every level (narrowed to the active holds' `After` reach whenever earlier levels are held),
    // and for the running level when they are the level's root boxes. A bound already listed is
    // passed over only when the listed one holds wherever this one does, so a bound listed for
    // the running level alone is still fixed for the rest of the solve.
    fn share(&mut self, reading: &store::Reading) {
        let trail = self.lp.trail();
        let global = self
            .store
            .global(reading, trail.base(), &trail.base_steering());
        let after = |h: &hold::Hold| level::View::new(h.level(), level::Position::Earlier).after();
        let unheld = self.shared.held().is_empty();
        let validity = match global {
            Some(global) => {
                validity::Validity::joined(global.validity(), self.shared.held().iter().map(after))
                    .filter(|v| v.reach().holds_at(self.shared.level().id()))
            }
            None => self.store.level(reading),
        };
        let Some(validity) = validity else {
            return;
        };

        for change in reading.changes() {
            let Some(change) = space::Space::outward(self.context.domain(), change.problem())
            else {
                continue;
            };
            let known = self.shared.fixings().fixings().iter().any(|fixing| {
                fixing.change() == change && fixing.validity().reach().covers(validity.reach())
            });
            if known {
                continue;
            }
            match (global, unheld) {
                (Some(global), true) => global.tighten_global(self.shared, change),
                _ => self.shared.fix(change, validity),
            }
        }
    }

    // Whether each bound of a reading follows from a row side its record rests on, read alone
    // over the boxes in force before it; a side that cannot be read counts as following.
    fn replays(&self, reading: &store::Reading) -> bool {
        let Some(expansion) = self.store.expand(reading.reason()) else {
            return false;
        };
        let formulation = self.lp.formulation();

        reading.changes().iter().all(|change| {
            expansion.rows().iter().any(|row| {
                row.gives(
                    formulation.problem(),
                    formulation.map(),
                    self.lp.trail().boxes(),
                    *change,
                ) != Some(false)
            })
        })
    }

    fn closed(&mut self, site: record::Site, depth: u32) {
        self.shared
            .record()
            .event(record::Event::Pruned(record::Prune { site, depth }));
    }
}
