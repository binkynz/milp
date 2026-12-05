//! Node arrival, domain propagation, conflict sweeps, and tie-order pruning before LP solving.
//!
//! # References
//!
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

mod clause {
    //! Watched-literal propagation and first-UIP trail conflict analysis at search nodes.
    //!
    //! # References
    //!
    //! - Lintao Zhang, Conor F. Madigan, Matthew H. Moskewicz, Sharad Malik (2001). Efficient conflict driven learning in a Boolean satisfiability solver. In Proc. ICCAD 2001, IEEE, pp. 279-285.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::collections::BTreeSet;

    use milp_core::control::{tally, work};
    use milp_core::invariant;
    use milp_core::lp::{self, domain, propagation, trail};
    use milp_core::model::level;
    use milp_core::space::{self, record, shared, validity};

    use super::stored;
    use crate::conflict;
    use crate::conflict::clause::{literal, propagate};
    use crate::conflict::resolve;
    use crate::tree::{lowered, root};

    // Outcome of the pre-propagation learned-clause sweep at a node.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Sweep {
        Open,
        Closed,
    }

    impl<'v, 'c, S, A> super::Visit<'v, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        // Cheap pre-propagation watched-literal pass when learned clauses are present, tightening
        // boxes before row propagation reads the domain or closing immediately on a clause conflict.
        pub(super) fn pre_propagate_clauses(
            &mut self,
            depth: u32,
        ) -> Result<(Sweep, work::Units), invariant::Error> {
            let none = work::Units::new(0);
            let settings = self.context.settings().propagation.conflict;
            if settings.clauses == conflict::Learning::Off || self.tree.clauses().is_empty() {
                return Ok((Sweep::Open, none));
            }

            let weights = self.context.weights();
            let prop = self
                .tree
                .clauses_mut()
                .propagate(self.lp, depth, settings.sweep)?;
            let (touched, conflict) = match prop {
                propagate::Propagation::Tightened { touched, .. } => (touched, None),
                propagate::Propagation::Conflict { clause_id, touched } => {
                    (touched, Some(clause_id))
                }
            };

            let mut pre_work = none;
            if touched > 0 {
                self.shared.count(
                    tally::Tally::conflict(0, touched)
                        .add(tally::Tally::priced(tally::Priced::visit(touched))),
                );
                pre_work = pre_work.add(weights.visit(touched));
            }
            if let Some(clause_id) = conflict {
                let analysed =
                    self.resolve_conflict(resolve::Conflict::Clause { id: clause_id }, depth);
                self.closed(record::Site::ConflictEmpty, depth);
                return Ok((Sweep::Closed, pre_work.add(analysed)));
            }

            Ok((Sweep::Open, pre_work))
        }

        // Runs watched-literal propagation on the level's learned clauses, alternating with row
        // propagation when clauses tighten new bounds so multi-step clause/row chains reach fixpoint
        // within a deterministic round and sweep cap.
        pub(super) fn propagate_clauses(
            &mut self,
            mut domain: domain::Domain,
            depth: u32,
            mut work: work::Units,
            fixpoint: &mut Option<root::Fixpoint>,
        ) -> Result<(Option<(domain::Domain, u64)>, work::Units), invariant::Error> {
            const MAX_ROUNDS: usize = 4;
            let settings = self.context.settings().propagation.conflict;
            let weights = self.context.weights();
            let level = self.shared.level().id();
            let mut remaining = settings.sweep;
            let mut clause_tightenings: u64 = 0;

            for _ in 0..MAX_ROUNDS {
                if remaining == 0 || self.tree.clauses().is_empty() {
                    break;
                }
                let outcome = self
                    .tree
                    .clauses_mut()
                    .propagate(self.lp, depth, remaining)?;
                let (changes, touched, conflict) = match outcome {
                    propagate::Propagation::Tightened { changes, touched } => {
                        (changes, touched, None)
                    }
                    propagate::Propagation::Conflict { clause_id, touched } => {
                        (Vec::new(), touched, Some(clause_id))
                    }
                };
                remaining = remaining.saturating_sub(touched);
                if touched > 0 {
                    self.shared.count(
                        tally::Tally::conflict(0, touched)
                            .add(tally::Tally::priced(tally::Priced::visit(touched))),
                    );
                    work = work.add(weights.visit(touched));
                }
                if let Some(clause_id) = conflict {
                    let analysed =
                        self.resolve_conflict(resolve::Conflict::Clause { id: clause_id }, depth);
                    work = work.add(analysed);
                    self.closed(record::Site::ConflictEmpty, depth);
                    return Ok((None, work));
                }
                if changes.is_empty() {
                    break;
                }
                clause_tightenings = clause_tightenings.saturating_add(changes.len() as u64);
                let entries = domain.entries(&changes);
                self.shared.count(tally::Tally::narrowing(entries));
                work = work.add(weights.narrowed(entries));
                domain = domain.with(&changes);

                // Re-propagate rows after clause unit tightenings so new row bounds feed back into
                // watched literals and into 1-UIP conflict resolution if a wipeout occurs.
                let seed = (*fixpoint).and_then(|stamp| stamp.changed_columns(self.lp));
                let steering = self.lp.trail().steering();
                let (formulation, engine) = self.lp.parts();
                let propagated =
                    propagation::Propagator::new(formulation, level, weights, self.context.grain())
                        .run_sided_changed(engine, &domain, &steering, seed.as_deref());
                let prop_touched = propagated.touched();
                self.shared.count(
                    tally::Tally::propagation(prop_touched)
                        .add(tally::Tally::priced(tally::Priced::visit(prop_touched))),
                );
                work = work.add(weights.visit(prop_touched));
                match propagated {
                    propagation::Propagated::Empty { source, log, .. } => {
                        let analysed = self.resolve_conflict(
                            resolve::Conflict::Propagation { source, log: &log },
                            depth,
                        );
                        work = work.add(analysed);
                        self.closed(record::Site::PropagationEmpty, depth);
                        return Ok((None, work));
                    }
                    propagation::Propagated::Tightened {
                        domain: next,
                        changes: prop_changes,
                        log,
                        completion,
                        ..
                    } => {
                        let row_changed = !prop_changes.is_empty();
                        if row_changed {
                            clause_tightenings =
                                clause_tightenings.saturating_add(prop_changes.len() as u64);
                            match self.lp.propagate(&prop_changes, &log, depth)? {
                                lp::Arrival::Ready => domain = next,
                                lp::Arrival::Empty => {
                                    self.closed(record::Site::BoxEmpty, depth);
                                    return Ok((None, work));
                                }
                            }
                        }
                        let store_seed = stored::merge_changed(seed, &prop_changes);
                        let (stored_outcome, stored_work) =
                            self.propagate_stored(domain, store_seed, depth, completion)?;
                        work = work.add(stored_work);
                        match stored_outcome {
                            stored::StoredOutcome::Empty => return Ok((None, work)),
                            stored::StoredOutcome::Open {
                                domain: after_store,
                                tightened,
                                fixpoint: next_fixpoint,
                                tightenings: stored_tightenings,
                            } => {
                                domain = after_store;
                                *fixpoint = next_fixpoint;
                                clause_tightenings =
                                    clause_tightenings.saturating_add(stored_tightenings);
                                if !row_changed && tightened == stored::Tightened::No {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            Ok((Some((domain, clause_tightenings)), work))
        }

        // Runs exact first-UIP conflict resolution over the trail when `Learning::On` and `depth > 0`,
        // meters all entries read (including live-reason scanning and store insertion/eviction), and
        // inserts any learned clause into the level's clause store.
        pub(super) fn resolve_conflict(
            &mut self,
            conflict: resolve::Conflict<'_>,
            depth: u32,
        ) -> work::Units {
            let settings = self.context.settings().propagation.conflict;
            if settings.clauses == conflict::Learning::Off || depth == 0 {
                return work::Units::new(0);
            }
            let weights = self.context.weights();
            let level = self.shared.level().id();
            let outcome = resolve::Resolver::new(
                self.lp,
                self.pool,
                self.store,
                self.tree.clauses(),
                level,
                settings.analysis,
            )
            .resolve(conflict, depth);

            let mut total_touched = outcome.touched;
            for cid in outcome.resolved_clauses {
                self.tree.clauses_mut().bump_resolved(cid);
            }
            if !outcome.resolved_columns.is_empty() {
                self.tree.queue_conflict_columns(&outcome.resolved_columns);
            }
            if let Some((literals, scope)) = outcome.clause {
                let unit_global = if literals.len() == 1
                    && scope == literal::Scope::Global
                    && self.shared.record().sink().is_none()
                {
                    literals.first().copied()
                } else {
                    None
                };
                let live: BTreeSet<trail::ClauseRef> =
                    if self.tree.clauses().needs_eviction(literals.len()) {
                        let entries = self.lp.trail().entries();
                        total_touched = total_touched.saturating_add(entries.len() as u64);
                        entries
                            .iter()
                            .filter_map(|entry| match entry.reason() {
                                trail::Reason::Clause(id) => Some(id),
                                _ => None,
                            })
                            .collect()
                    } else {
                        BTreeSet::new()
                    };
                let (_, insert_touched) =
                    self.tree
                        .clauses_mut()
                        .insert_with_lbd(literals, scope, outcome.lbd, &live);
                total_touched = total_touched.saturating_add(insert_touched);
                if let Some(unit) = unit_global {
                    self.push_global_unit(unit);
                }
            }
            if total_touched > 0 {
                self.shared.count(tally::Tally::conflict(total_touched, 0));
            }

            weights.propagation(total_touched)
        }

        fn push_global_unit(&mut self, lit: literal::Literal) {
            if !literal::safe_to_tighten(self.lp.trail(), lit) {
                return;
            }
            let after = |held: &milp_core::space::hold::Hold| {
                level::View::new(held.level(), level::Position::Earlier).after()
            };
            let Some(validity) = self.lp.formulation().validity().and_then(|base| {
                validity::Validity::joined(base.unscoped(), self.shared.held().iter().map(after))
            }) else {
                return;
            };
            let Some(out) = space::Space::outward(self.context.domain(), lit.to_change().problem())
            else {
                return;
            };
            let known = self.shared.fixings().fixings().iter().any(|fixing| {
                fixing.change() == out && fixing.validity().reach().covers(validity.reach())
            });
            if !known {
                self.shared.fix(out, validity);
            }
        }
    }
}
mod stored {
    //! Interleaved clique, implication, and row bound propagation to fixpoint at search nodes.
    //!
    //! # References
    //!
    //! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer programming problems. ORSA Journal on Computing 6(4):445-454.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use milp_core::control::{tally, work};
    use milp_core::invariant;
    use milp_core::lp::{self, change, column, domain, propagation};
    use milp_core::space::{record, shared};

    use crate::conflict::resolve;
    use crate::tree::{lowered, propagate, root};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum Tightened {
        No,
        Yes,
    }

    pub(super) enum StoredOutcome {
        Empty,
        Open {
            domain: domain::Domain,
            tightened: Tightened,
            fixpoint: Option<root::Fixpoint>,
            tightenings: u64,
        },
    }

    pub(super) fn merge_changed(
        seed: Option<Vec<column::Id>>,
        changes: &[change::Change],
    ) -> Option<Vec<column::Id>> {
        let mut columns = seed?;
        if !changes.is_empty() {
            columns.extend(changes.iter().map(change::Change::column));
            if columns.len() > 1 {
                columns.sort_unstable_by_key(|col| col.slot());
                columns.dedup();
            }
        }

        Some(columns)
    }

    impl<'v, 'c, S, A> super::Visit<'v, 'c, S, A>
    where
        S: shared::Shared<Witness = A::Witness>,
        A: lowered::Lowered,
    {
        // Runs changed-column stored clique/implication propagation and, whenever stored records
        // tighten new bounds, alternates with incremental row propagation up to a bounded round cap
        // so downstream row tightenings and conflicts are found before LP solving and `fixpoint`
        // remains a sound joint fixpoint of rows and stored records.
        pub(super) fn propagate_stored(
            &mut self,
            mut domain: domain::Domain,
            initial_seed: Option<Vec<column::Id>>,
            depth: u32,
            initial_completion: propagation::Completion,
        ) -> Result<(StoredOutcome, work::Units), invariant::Error> {
            const MAX_ROUNDS: usize = 4;
            let weights = self.context.weights();
            let level = self.shared.level().id();
            let mut work = work::Units::new(0);
            let mut row_complete = initial_completion == propagation::Completion::Complete;
            let mut store_complete = true;
            let mut tightened = Tightened::No;
            let mut tightenings: u64 = 0;
            let mut next_seed = initial_seed;

            for round in 0..MAX_ROUNDS {
                let mut stored =
                    propagate::Stored::new(self.lp, self.shared, self.store, self.context);
                let (outcome, spent) = stored.run_changed(domain, next_seed.as_deref(), depth)?;
                work = work.add(spent);
                let (next_domain, stored_changed, completion) = match outcome {
                    propagate::Outcome::Open {
                        domain,
                        changed,
                        completion,
                    } => (domain, changed, completion),
                    propagate::Outcome::Empty => return Ok((StoredOutcome::Empty, work)),
                };
                domain = next_domain;
                if completion == propagation::Completion::Truncated {
                    store_complete = false;
                }
                if stored_changed.is_empty() {
                    break;
                }
                tightened = Tightened::Yes;
                tightenings = tightenings.saturating_add(stored_changed.len() as u64);

                let steering = self.lp.trail().steering();
                let (formulation, engine) = self.lp.parts();
                let reprop =
                    propagation::Propagator::new(formulation, level, weights, self.context.grain())
                        .run_sided_changed(engine, &domain, &steering, Some(&stored_changed));
                let reprop_touched = reprop.touched();
                self.shared.count(
                    tally::Tally::propagation(reprop_touched)
                        .add(tally::Tally::priced(tally::Priced::visit(reprop_touched))),
                );
                work = work.add(weights.visit(reprop_touched));
                match reprop {
                    propagation::Propagated::Empty { source, log, .. } => {
                        let analysed = self.resolve_conflict(
                            resolve::Conflict::Propagation { source, log: &log },
                            depth,
                        );
                        self.closed(record::Site::PropagationEmpty, depth);
                        if let Some(closing) = self.closing.as_deref() {
                            closing.emptied(self.lp, depth, source, &domain);
                        }
                        return Ok((StoredOutcome::Empty, work.add(analysed)));
                    }
                    propagation::Propagated::Tightened {
                        domain: after_row,
                        changes: row_changes,
                        log,
                        completion: row_completion,
                        ..
                    } => {
                        if row_completion == propagation::Completion::Truncated {
                            row_complete = false;
                        }
                        if row_changes.is_empty() {
                            break;
                        }
                        tightenings = tightenings.saturating_add(row_changes.len() as u64);
                        match self.lp.propagate(&row_changes, &log, depth)? {
                            lp::Arrival::Ready => {
                                debug_assert!(
                                    self.lp.consistent(),
                                    "the trail holds the engine's boxes after stored follow-up propagation"
                                );
                                domain = after_row;
                                if round + 1 == MAX_ROUNDS {
                                    store_complete = false;
                                    break;
                                }
                                let mut cols: Vec<column::Id> =
                                    row_changes.iter().map(change::Change::column).collect();
                                if cols.len() > 1 {
                                    cols.sort_unstable_by_key(|col| col.slot());
                                    cols.dedup();
                                }
                                next_seed = Some(cols);
                            }
                            lp::Arrival::Empty => {
                                self.closed(record::Site::BoxEmpty, depth);
                                return Ok((StoredOutcome::Empty, work));
                            }
                        }
                    }
                }
            }

            let fixpoint = (row_complete && store_complete).then(|| root::Fixpoint::at(self.lp));

            Ok((
                StoredOutcome::Open {
                    domain,
                    tightened,
                    fixpoint,
                    tightenings,
                },
                work,
            ))
        }
    }
}

use milp_core::control::{tally, work};
use milp_core::cut::conflict::{self as cut_conflict, propagator};
use milp_core::cut::{node as cut_node, pool};
use milp_core::lp::structure::store;
use milp_core::lp::{self, column, domain, emptying, objective, propagation, trail};
use milp_core::space::{record, shared};
use milp_core::{cut, invariant};

use crate::conflict;
use crate::conflict::resolve;
use crate::node::{self, bound, fork, path};
use crate::tree::{self, approach, closing, context, lowered, root, tie};

/// Borrowed handles for one [`Visit`] call.
pub struct Request<'v, 'c, S, A> {
    /// Node LP engine and trail.
    pub lp: &'v mut lp::NodeLp,
    /// Shared cut pool.
    pub pool: &'v mut pool::CutPool,
    /// Structural clique and implication store.
    pub store: &'v store::Store,
    /// Active level search tree.
    pub tree: &'v mut tree::Tree,
    /// Shared level state.
    pub shared: &'v mut S,
    /// Immutable solve context.
    pub context: context::Context<'c, A>,
    /// Optional conflict and shadow closing observer.
    pub closing: Option<&'v mut closing::Closing>,
}

/// Prepares one open node for its LP solve by arriving on the trail, attaching local cuts,
/// running row/store/conflict/objective propagation, and checking domination and tie pruning.
pub struct Visit<'v, 'c, S, A> {
    lp: &'v mut lp::NodeLp,
    pool: &'v mut pool::CutPool,
    store: &'v store::Store,
    tree: &'v mut tree::Tree,
    shared: &'v mut S,
    context: context::Context<'c, A>,
    closing: Option<&'v mut closing::Closing>,
}

impl<'v, 'c, S, A> Visit<'v, 'c, S, A>
where
    S: shared::Shared<Witness = A::Witness>,
    A: lowered::Lowered,
{
    /// Creates a node visitor from `request`.
    pub fn new(request: Request<'v, 'c, S, A>) -> Visit<'v, 'c, S, A> {
        Visit {
            lp: request.lp,
            pool: request.pool,
            store: request.store,
            tree: request.tree,
            shared: request.shared,
            context: request.context,
            closing: request.closing,
        }
    }

    /// Visits `next`, returning `(result, work)` including the per-node fixed work charge.
    pub fn run(
        mut self,
        next: approach::Next,
    ) -> (Result<Prepared, invariant::Error>, work::Units) {
        let charge = work::Units::new(u64::from(self.context.weights().node));
        self.shared.count(tally::Tally::visited(1));
        // The rows the level's proofs made since the last node was taken go to the pool before
        // this one reads anything.
        if let Some(closing) = self.closing.as_deref_mut() {
            let stated = closing.commit(self.lp, self.pool, self.shared.held(), None);
            let level = self.shared.level().id();
            if let Some(sink) = self.shared.record().sink() {
                for (at, stated) in stated {
                    let at = cut::RowRef::Conflict(at);
                    match stated {
                        Some(stated) => sink.derived(level, at, stated),
                        None => sink.unstated(level, at, None),
                    }
                }
            }
        }
        let (visited, work) = self.process(next);

        (visited, charge.add(work))
    }

    fn process(
        mut self,
        next: approach::Next,
    ) -> (Result<Prepared, invariant::Error>, work::Units) {
        let none = work::Units::new(0);
        let weights = self.context.weights();
        let pruned = || Ok(Prepared::Settled(Visited::Pruned));
        let approach = next.approach();
        let node = next.into_node();
        let depth = node.depth();
        let value = self.shared.value();
        self.tree.set_last_inference(0);
        self.tree.clear_current_fixpoint();
        let parent_fixpoint = self.tree.take_arriving_fixpoint();
        if self.tree.dominated(node.bound(), value) {
            self.closed(record::Site::Dominated, depth);
            return (pruned(), none);
        }

        let route = match approach.arrive(self.lp, self.tree.root().mark(), &node) {
            Err(error) => return (Err(error), none),
            Ok((route, arrival)) => {
                debug_assert!(
                    arrival == lp::Arrival::Empty || self.lp.consistent(),
                    "the trail holds the engine's boxes on every route"
                );
                self.shared.record().event(record::Event::Arrived(route));
                if arrival == lp::Arrival::Empty {
                    self.closed(record::Site::BoxEmpty, depth);
                    // A caller that writes a proof hears the decision on the node's path that
                    // crossed its column's other side.
                    if self.shared.record().sink().is_some() {
                        let emptied =
                            emptying::Emptying::new(self.lp).crossed(node.path().decisions().map(
                                |decision| (decision.change(), decision.reason(), decision.depth()),
                            ));
                        self.emptied(&node, record::Site::BoxEmpty, emptied);
                    }
                    return (pruned(), none);
                }
                route
            }
        };
        let attachment = match self.batch(&node) {
            Ok(attachment) => attachment,
            Err(error) => return (Err(error), none),
        };
        let synced_fixings = match self.sync_global_fixings(route, depth) {
            Ok(synced) => synced,
            Err(error) => return (Err(error), none),
        };
        if !synced_fixings.open() {
            self.closed(record::Site::BoxEmpty, depth);
            return (pruned(), none);
        }

        let pre_work = match self.pre_propagate_clauses(depth) {
            Ok((clause::Sweep::Open, work)) => work,
            Ok((clause::Sweep::Closed, work)) => return (pruned(), work),
            Err(error) => return (Err(error), none),
        };

        let level = self.shared.level().id();
        let base_fixpoint = match route {
            record::Route::Plunge | record::Route::Resume => parent_fixpoint,
            record::Route::Jump | record::Route::Fallback => self.tree.root().fixpoint(),
        };
        let seed: Option<Vec<column::Id>> = match (attachment, base_fixpoint, synced_fixings) {
            (BatchAttachment::None, Some(fixpoint), GlobalFixings::Unchanged) => {
                fixpoint.changed_columns(self.lp)
            }
            _ => None,
        };
        let steering = self.lp.trail().steering();
        let (formulation, engine) = self.lp.parts();
        let Some(start) = domain::Domain::read(engine, formulation.map(), steering.clone()) else {
            return (
                Err(invariant::Error::new(&"search::visit::process")),
                pre_work,
            );
        };
        let propagated =
            propagation::Propagator::new(formulation, level, weights, self.context.grain())
                .run_sided_changed(engine, &start, &steering, seed.as_deref());
        self.shared
            .count(
                tally::Tally::propagation(propagated.touched()).add(tally::Tally::priced(
                    tally::Priced::visit(propagated.touched()),
                )),
            );
        let (domain, touched, completion, store_seed, row_tightenings) = match propagated {
            propagation::Propagated::Empty {
                touched,
                source,
                log,
            } => {
                let analysed = self
                    .resolve_conflict(resolve::Conflict::Propagation { source, log: &log }, depth);
                self.closed(record::Site::PropagationEmpty, depth);
                // A caller that writes a proof hears what emptied the box: the run's tightenings
                // and the row it could not meet.
                if self.shared.record().sink().is_some() {
                    let emptied = emptying::Emptying::new(self.lp).propagated(&log, source, depth);
                    self.emptied(&node, record::Site::PropagationEmpty, emptied);
                }
                if let Some(closing) = self.closing.as_deref() {
                    closing.emptied(self.lp, depth, source, &start);
                }
                return (pruned(), pre_work.add(weights.visit(touched)).add(analysed));
            }
            propagation::Propagated::Tightened {
                domain,
                changes,
                log,
                touched,
                completion,
            } => match self.lp.propagate(&changes, &log, depth) {
                Ok(lp::Arrival::Ready) => {
                    debug_assert!(
                        self.lp.consistent(),
                        "the trail holds the engine's boxes after propagation"
                    );
                    let store_seed = stored::merge_changed(seed, &changes);
                    (
                        domain,
                        touched,
                        completion,
                        store_seed,
                        changes.len() as u64,
                    )
                }
                Ok(lp::Arrival::Empty) => {
                    self.closed(record::Site::BoxEmpty, depth);
                    return (pruned(), pre_work.add(weights.visit(touched)));
                }
                Err(error) => return (Err(error), pre_work.add(weights.visit(touched))),
            },
        };
        let (domain, stored_work, mut node_fixpoint, stored_tightenings) =
            match self.propagate_stored(domain, store_seed, depth, completion) {
                Ok((
                    stored::StoredOutcome::Open {
                        domain,
                        fixpoint,
                        tightenings,
                        ..
                    },
                    work,
                )) => (domain, work, fixpoint, tightenings),
                Ok((stored::StoredOutcome::Empty, work)) => {
                    return (pruned(), pre_work.add(weights.visit(touched)).add(work));
                }
                Err(error) => return (Err(error), pre_work.add(weights.visit(touched))),
            };
        if let Some(root_fixpoint) = node_fixpoint
            && node.place() == node::Place::Root
            && attachment == BatchAttachment::None
            && self.lp.trail().entries().len() == self.tree.root().mark().trail().entries()
        {
            self.tree.record_root_fixpoint(root_fixpoint);
        }
        let work = pre_work.add(weights.visit(touched)).add(stored_work);
        let (domain, clause_tightenings, work) =
            match self.learned(&node, domain, work, &mut node_fixpoint) {
                Ok((Some((domain, clause_tightenings)), work)) => {
                    (domain, clause_tightenings, work)
                }
                Ok((None, work)) => return (pruned(), work),
                Err(error) => return (Err(error), pre_work.add(weights.visit(touched))),
            };
        if node.origin().is_some() {
            let inferred = row_tightenings
                .saturating_add(stored_tightenings)
                .saturating_add(clause_tightenings);
            self.tree.set_last_inference(inferred);
        }
        self.shared.count(
            tally::Tally::trail(self.lp.take_trailed()).add(tally::Tally::apart(
                tally::Apart::undo(self.lp.take_untrailed()),
            )),
        );
        if let Some(closing) = self.closing.as_deref() {
            closing.visit(self.lp, &domain, node.lineage(), depth);
        }

        if self.tree.contested(node.bound(), value)
            && let Some(incumbent) = self.shared.incumbent()
            && tie::Test::new(&domain).verdict(
                tie::Order::new(
                    self.lp.formulation(),
                    &self.context.domain().rank(incumbent.proof().witness()),
                )
                .coordinates(),
            ) == tie::Verdict::Prune
        {
            self.closed(record::Site::Tie, depth);
            return (pruned(), work);
        }

        self.tree.set_current_fixpoint(node_fixpoint);
        (Ok(Prepared::Ready { node, domain }), work)
    }

    fn learned(
        &mut self,
        node: &node::Node,
        domain: domain::Domain,
        work: work::Units,
        fixpoint: &mut Option<root::Fixpoint>,
    ) -> Result<(Option<(domain::Domain, u64)>, work::Units), invariant::Error> {
        let at = || invariant::Error::new(&"search::visit::learned");
        let depth = node.depth();
        let settings = self.context.settings().propagation.conflict;
        let weights = self.context.weights();
        let level = self.shared.level().id();
        let mut domain = domain;
        let mut work = work;
        let mut tightenings: u64 = 0;

        if settings.proofs == conflict::Switch::On {
            let swept = propagator::Propagator::new(
                self.pool,
                self.lp.formulation().map(),
                level,
                settings.sweep,
            )
            .run(&domain);
            let (readings, touched, emptied) = match swept {
                cut_conflict::Swept::Tightened {
                    domain: left,
                    readings,
                    touched,
                } => {
                    domain = left;
                    (readings, touched, None)
                }
                cut_conflict::Swept::Empty {
                    at,
                    readings,
                    touched,
                } => (readings, touched, Some(at)),
            };
            self.shared.count(
                tally::Tally::conflict(0, touched)
                    .add(tally::Tally::priced(tally::Priced::visit(touched))),
            );
            work = work.add(weights.visit(touched));
            if let Some(emptied) = emptied {
                let analysed = self.resolve_conflict(resolve::Conflict::Row { at: emptied }, depth);
                work = work.add(analysed);
                self.closed(record::Site::ConflictEmpty, depth);
                if self.shared.record().sink().is_some() {
                    let readings = readings.iter().map(|reading| {
                        (
                            reading.changes(),
                            trail::Reason::Pool(cut::RowRef::Conflict(reading.at())),
                        )
                    });
                    let emptied = emptying::Emptying::new(self.lp).swept(
                        readings,
                        cut::RowRef::Conflict(emptied),
                        depth,
                    );
                    self.emptied(node, record::Site::ConflictEmpty, emptied);
                }
                return Ok((None, work));
            }
            for reading in &readings {
                let reason = trail::Reason::Pool(cut::RowRef::Conflict(reading.at()));
                let arrival = self.lp.tighten(reading.changes(), reason, depth)?;
                if arrival == lp::Arrival::Empty {
                    self.closed(record::Site::BoxEmpty, depth);
                    if self.shared.record().sink().is_some() {
                        let emptied = emptying::Emptying::new(self.lp).crossed(
                            reading
                                .changes()
                                .iter()
                                .map(|change| (*change, reason, depth)),
                        );
                        self.emptied(node, record::Site::BoxEmpty, emptied);
                    }
                    return Ok((None, work));
                }
            }
        }

        if settings.clauses == conflict::Learning::On {
            match self.propagate_clauses(domain, depth, work, fixpoint)? {
                (Some((left, clause_tightenings)), spent) => {
                    domain = left;
                    tightenings = tightenings.saturating_add(clause_tightenings);
                    work = spent;
                }
                (None, spent) => return Ok((None, spent)),
            }
        }

        if settings.objective == conflict::Switch::On && settings.levels.reads(self.tree.position())
        {
            let objective = self
                .lp
                .formulation()
                .objective(level)
                .cloned()
                .ok_or_else(at)?;
            let admitted = self
                .context
                .settings()
                .propagation
                .cutoff
                .admits(self.lp.formulation(), level);
            let cutoff = self
                .shared
                .value()
                .filter(|_| objective.certified() == objective::Certified::Yes && admitted)
                .and_then(|value| objective.cutoff(value, self.tree.position()));
            if let Some(cutoff) = cutoff {
                let costs = self.lp.analysis().costs(objective.id()).ok_or_else(at)?;
                let bounding = conflict::Bounding::new(&costs, cutoff);
                self.shared
                    .count(
                        tally::Tally::objective(bounding.support()).add(tally::Tally::priced(
                            tally::Priced::visit(bounding.support()),
                        )),
                    );
                work = work.add(weights.visit(bounding.support()));
                let Some(changes) = bounding.read(&domain, self.lp.formulation().map()) else {
                    self.closed(record::Site::ObjectiveEmpty, depth);
                    return Ok((None, work));
                };
                if !changes.is_empty() {
                    let arrival =
                        self.lp
                            .tighten(&changes, trail::Reason::Objective(level), depth)?;
                    if arrival == lp::Arrival::Empty {
                        self.closed(record::Site::BoxEmpty, depth);
                        return Ok((None, work));
                    }
                    let entries = domain.entries(&changes);
                    self.shared.count(tally::Tally::narrowing(entries));
                    work = work.add(weights.narrowed(entries));
                    domain = domain.with(&changes);
                }
            }
        }
        debug_assert!(
            self.lp.consistent(),
            "the trail holds the engine's boxes after what was learned is read"
        );

        Ok((Some((domain, tightenings)), work))
    }

    fn emptied(
        &mut self,
        node: &node::Node,
        site: record::Site,
        emptied: Option<milp_core::certificate::Emptied>,
    ) {
        let ids: Vec<milp_core::space::node::NodeId> = node.lineage().ids().collect();
        let own = match node.place() {
            node::Place::Root => None,
            node::Place::Child => node
                .own()
                .next()
                .map(|decision| decision.change().problem()),
        };
        if let Some(sink) = self.shared.record().sink() {
            sink.closed(&ids, own, site, emptied);
        }
    }

    fn closed(&mut self, site: record::Site, depth: u32) {
        self.shared
            .record()
            .event(record::Event::Pruned(record::Prune { site, depth }));
    }

    fn batch(&mut self, node: &node::Node) -> Result<BatchAttachment, invariant::Error> {
        let purged = self.tree.take_purged();
        if purged.is_empty() && self.tree.local().is_empty() {
            self.lp.at(node.lineage().clone());
            return Ok(BatchAttachment::None);
        }
        let purge = self.context.cuts().settings().purge;

        cut_node::NodeBatch::new(self.lp, self.pool, self.tree.local_mut())
            .run(node.lineage().clone(), &purged, purge)
            .map(|applied| match applied.attached > 0 {
                true => BatchAttachment::Attached,
                false => BatchAttachment::None,
            })
    }

    fn sync_global_fixings(
        &mut self,
        route: record::Route,
        depth: u32,
    ) -> Result<GlobalFixings, invariant::Error> {
        if !matches!(route, record::Route::Plunge | record::Route::Resume)
            || self.shared.record().sink().is_some()
        {
            return Ok(GlobalFixings::Unchanged);
        }
        let fixings = self.shared.fixings();
        let from = self.tree.root().fixed();
        if fixings.len() <= from {
            return Ok(GlobalFixings::Unchanged);
        }
        let decisions =
            path::Decision::fixings(fixings, from, self.context.domain(), self.lp.formulation())
                .ok_or_else(|| invariant::Error::new(&"search::visit::sync_global_fixings"))?;
        let before = self.lp.trail().entries().len();
        for decision in decisions {
            if self
                .lp
                .tighten(&[decision.change()], decision.reason(), depth)?
                == lp::Arrival::Empty
            {
                return Ok(GlobalFixings::Empty);
            }
        }
        Ok(match self.lp.trail().entries().len() > before {
            true => GlobalFixings::Tightened,
            false => GlobalFixings::Unchanged,
        })
    }
}

/// Outcome of pre-LP node preparation in [`Visit::run`].
#[derive(Clone, Debug)]
pub enum Prepared {
    /// Node settled without needing an LP solve.
    Settled(Visited),
    /// Node is ready to enter [`crate::tree::process::Process`] with tightened `domain`.
    Ready {
        /// Open node record.
        node: node::Node,
        /// Post-propagation variable domain.
        domain: domain::Domain,
    },
}

/// Final outcome of processing a single branch-and-bound node.
#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "one per node visit, moved once; a box would allocate at every branching"
)]
pub enum Visited {
    /// Node closed with no strictly better solution below it.
    Pruned,
    /// Node split into two children described by the fork.
    Branched(fork::Fork),
    /// First LP solve hit its pivot cap; node is requeued for a single retry.
    Retry(node::Node),
    /// Node could not be solved on retry (or was abandoned) and stays open with its proven bound.
    Stuck(bound::Bound),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchAttachment {
    None,
    Attached,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GlobalFixings {
    Unchanged,
    Tightened,
    Empty,
}

impl GlobalFixings {
    fn open(self) -> bool {
        self != GlobalFixings::Empty
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use milp_core::certificate::proof;
    use milp_core::control::{job, net, tally, work};
    use milp_core::cut::{families, gomory, local, pool, settings as cut_settings};
    use milp_core::invariant;
    use milp_core::lp::structure::store;
    use milp_core::lp::{
        self, boxes, change, chunk, domain, emptying, formulation, propagation, vertex,
    };
    use milp_core::model::{
        builder, column as core_column, level, problem, row as core_row, value,
    };
    use milp_core::space::{
        self, acceptor, change as core_change, hold, method, node as core_node, point, record,
        shared as core_shared, solution,
    };
    use milp_core::testing::{enumerator, mixed, shared as test_shared};
    use milp_simplex::{basis, bound, column as engine_column, outcome, row as engine_row, solve};

    use crate::conflict::clause::literal;
    use crate::node::{bound as search_bound, fork};
    use crate::tree::{
        self, approach, constants, diving as heuristic, propagate, settings, settle, visit,
    };
    use crate::{branch, conflict};

    #[derive(Clone, Debug)]
    struct PureOracle {
        problem: Arc<problem::MipProblem>,
    }

    impl PureOracle {
        fn new(problem: Arc<problem::MipProblem>) -> PureOracle {
            PureOracle { problem }
        }

        fn level_value(&self, point: &point::Point, lvl: level::Id) -> i128 {
            let Some(level_def) = self.problem.objectives().level(lvl) else {
                return 0;
            };
            let Some(obj) = self.problem.objectives().objective(level_def.objective()) else {
                return level_def.offset();
            };
            let sum: i128 = obj
                .terms()
                .iter()
                .map(|(col, coeff)| {
                    let x = point.values().get(col.slot()).copied().unwrap_or(0);
                    i128::from(*coeff) * i128::from(x)
                })
                .sum();
            sum + level_def.offset()
        }

        fn ranked(&self, point: &point::Point, lvl: level::Id) -> solution::Rank {
            solution::Rank::new(vec![self.level_value(point, lvl)], Vec::new())
        }
    }

    impl acceptor::Acceptor for PureOracle {
        type Witness = point::Point;

        fn accept(
            &self,
            point: &point::Point,
            _meter: &mut work::Meter,
        ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
            Ok(proof::Accepted::new(
                point.clone(),
                self.ranked(point, level::Id::new(0)),
            ))
        }

        fn rank(&self, witness: &point::Point) -> solution::Rank {
            self.ranked(witness, level::Id::new(0))
        }
    }

    impl hold::HoldLowering for PureOracle {
        fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn support(&self, _level: level::Id) -> (Vec<core_column::Id>, Vec<core_row::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    impl milp_core::cut::base::BaseSource for PureOracle {}
    impl space::Space for PureOracle {}

    #[derive(Clone, Debug)]
    struct TestDomain {
        oracle: PureOracle,
        counters: record::Counters,
        tally: tally::Tally,
        routes: Vec<record::Route>,
        pruned: BTreeMap<record::Site, u64>,
    }

    impl TestDomain {
        fn new(oracle: PureOracle) -> TestDomain {
            TestDomain {
                oracle,
                counters: record::Counters::default(),
                tally: tally::Tally::default(),
                routes: Vec::new(),
                pruned: BTreeMap::new(),
            }
        }
    }

    impl record::Recorder for TestDomain {
        fn count(&mut self, tally: tally::Tally) {
            self.tally = self.tally.add(tally);
        }

        fn time(&mut self, _span: record::Span) {}

        fn event(&mut self, event: record::Event) {
            match event {
                record::Event::Arrived(route) => self.routes.push(route),
                record::Event::Pruned(prune) => {
                    *self.pruned.entry(prune.site).or_insert(0) += 1;
                }
                _ => {}
            }
        }
    }

    impl test_shared::Domain for TestDomain {
        type Witness = point::Point;
        type Rank = solution::Rank;
        type Method = ();

        fn rank(&self, witness: &point::Point, lvl: level::Id) -> Option<solution::Rank> {
            Some(self.oracle.ranked(witness, lvl))
        }

        fn value(&self, rank: &solution::Rank) -> value::Value {
            rank.value().unwrap_or(value::Value::from(i128::MAX))
        }

        fn counters(&self) -> &record::Counters {
            &self.counters
        }

        fn switched(&mut self, _level: level::View) {}
        fn found(&mut self, _by: (), _level: level::Id, _value: value::Value) {}
        fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}
        fn fixed(&mut self, _level: level::Id, _change: core_change::Change) {}
    }

    fn add_background_pairs(built: &mut builder::Builder, count: usize, tag: &mut u32) {
        for _ in 0..count {
            let a = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            let b = built
                .column(
                    engine_column::Bounds::new(0, 1).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            built
                .row(
                    vec![(a, 1), (b, 1)],
                    engine_row::Range::AtMost(2),
                    core_row::Origin::Model(core_row::Tag::new(*tag)),
                )
                .unwrap();
            *tag += 1;
        }
    }

    fn col_interval(
        dom: &domain::Domain,
        col: milp_core::lp::column::Id,
    ) -> Option<domain::Interval> {
        dom.boxes().get(col.slot()).copied()
    }

    // Builds a decoupled problem:
    //   - active block: x0, x1, x2, x3 in {0, 1}
    //     r0: x0 + x1 <= 1      (x0 = 1 => x1 = 0)
    //     r1: x1 + x2 >= 1      (x1 = 0 => x2 = 1)
    //     r2: x2 + x3 <= 1      (x2 = 1 => x3 = 0)
    //   - 20 independent background pairs (b_k0 + b_k1 <= 2) already at fixpoint at the root
    //     (40 nonzeros untouched by branching on x0..x3).
    fn decoupled_problem() -> (Arc<problem::MipProblem>, Vec<core_column::Id>) {
        let mut built = builder::Builder::new();
        let mut active = Vec::new();
        for _ in 0..4 {
            active.push(
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap(),
            );
        }
        let mut tag = 0_u32;
        for (terms, range) in [
            (
                vec![(*active.first().unwrap(), 1), (*active.get(1).unwrap(), 1)],
                engine_row::Range::AtMost(1),
            ),
            (
                vec![(*active.get(1).unwrap(), 1), (*active.get(2).unwrap(), 1)],
                engine_row::Range::AtLeast(1),
            ),
            (
                vec![(*active.get(2).unwrap(), 1), (*active.get(3).unwrap(), 1)],
                engine_row::Range::AtMost(1),
            ),
        ] {
            built
                .row(
                    terms,
                    range,
                    core_row::Origin::Model(core_row::Tag::new(tag)),
                )
                .unwrap();
            tag += 1;
        }
        add_background_pairs(&mut built, 20, &mut tag);

        let obj = built
            .objective(vec![(*active.first().unwrap(), 1)])
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        (Arc::new(built.build()), active)
    }

    fn solve_lp(node_lp: &mut lp::NodeLp) -> vertex::Vertex {
        match node_lp
            .engine_mut()
            .solve(solve::Request {
                budget: solve::Budget {
                    pivots: solve::Pivots::new(100_000),
                },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .unwrap()
        {
            outcome::Outcome::Optimal(view) => {
                vertex::Vertex::new(view.values().map(|(_, value)| value).collect())
            }
            other => panic!("expected optimal LP, got {other:?}"),
        }
    }

    fn test_constants(cfg: settings::Settings) -> constants::Constants {
        let slice = work::Units::new(200_000);
        constants::Constants::new(
            families::Families::of(families::Mode::Off),
            milp_core::cut::gomory::settings::Settings::default(),
            milp_core::cut::settings::Settings::default(),
            cfg,
            work::Weights::default(),
            work::Grain::new(slice, slice),
            net::SafetyNet::Off,
        )
    }

    #[test]
    fn incremental_propagation_on_plunge_resume_and_jump_skips_untouched_rows() {
        let (problem, active_core) = decoupled_problem();
        let total_nonzeros = 3 * 2 + 20 * 2; // 46 nonzeros total
        let form = formulation::Formulation::new(Arc::clone(&problem)).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let x0 = node_lp
            .formulation()
            .column(*active_core.first().unwrap())
            .unwrap();
        let x1 = node_lp
            .formulation()
            .column(*active_core.get(1).unwrap())
            .unwrap();
        let x2 = node_lp
            .formulation()
            .column(*active_core.get(2).unwrap())
            .unwrap();
        let x3 = node_lp
            .formulation()
            .column(*active_core.get(3).unwrap())
            .unwrap();

        let oracle = PureOracle::new(Arc::clone(&problem));
        let mut shared = test_shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(level::Id::new(0), level::Position::Last),
            (),
        );
        let mut pool = pool::CutPool::new();
        let store = store::Store::default();
        let weights = work::Weights::default();
        let consts = test_constants(settings::Settings::default());

        let mut tree = tree::Tree::new(tree::Init {
            level: level::Id::new(0),
            position: level::Position::Last,
            root: node_lp.mark(),
            bound: search_bound::Bound::Unknown,
            chunk: chunk::Chunk::new(&node_lp, weights),
            epoch: core_node::NodeId::epoch_of(level::Id::new(0), 0),
            separators: None,
            local: local::Local::default(),
        });

        // 1. Root visit: full sweep touches all 46 nonzeros and records root fixpoint!
        let root_next = tree.take(None).unwrap();
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut node_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut tree,
            shared: &mut shared,
            context: consts.context(&oracle),
            closing: None,
        })
        .run(root_next);
        let visit::Prepared::Ready {
            node: root_node, ..
        } = prepared.unwrap()
        else {
            panic!("root should be ready");
        };
        let root_touched = shared.domain().tally.propagated();
        assert_eq!(root_touched, total_nonzeros);

        // Solve root LP and split x0 into up (x0 >= 1) and down (x0 <= 0).
        let _ = solve_lp(&mut node_lp);
        let basis = node_lp.keep(basis::Weights::Keep);
        let candidate = branch::Candidate::new(x0, 0);
        let split = fork::Fork::new(
            root_node,
            candidate,
            basis,
            fork::Child::new(search_bound::Bound::Unknown, None),
            fork::Child::new(search_bound::Bound::Unknown, None),
        );
        let [up, down] = tree.children(&split);
        let parent_mark = node_lp.mark();
        let hold = node_lp.engine_mut().hold();
        let down_key = down.key();
        tree.push(down);
        tree.dive(up, approach::Sibling::new(down_key, parent_mark, hold));

        // 2. Plunge to `up` (x0 >= 1): cascades x1=0 -> x2=1 -> x3=0 WITHOUT touching the 20
        //    background rows!
        let before_plunge = shared.domain().tally.propagated();
        let plunge_next = tree.take(None).unwrap();
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut node_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut tree,
            shared: &mut shared,
            context: consts.context(&oracle),
            closing: None,
        })
        .run(plunge_next);
        let visit::Prepared::Ready {
            domain: up_domain, ..
        } = prepared.unwrap()
        else {
            panic!("up child should be ready");
        };
        let plunge_touched = shared.domain().tally.propagated() - before_plunge;
        assert_eq!(
            shared.domain().routes.last().copied(),
            Some(record::Route::Plunge)
        );
        assert!(
            plunge_touched < total_nonzeros,
            "plunge touched {plunge_touched} should be strictly less than full sweep {total_nonzeros}"
        );
        assert_eq!(
            col_interval(&up_domain, x1),
            Some(domain::Interval::new(0, 0))
        );
        assert_eq!(
            col_interval(&up_domain, x2),
            Some(domain::Interval::new(1, 1))
        );
        assert_eq!(
            col_interval(&up_domain, x3),
            Some(domain::Interval::new(0, 0))
        );

        // 3. Resume sibling `down` (x0 <= 0): arrives via Route::Resume, touches ONLY r0 (2 nonzeros).
        tree.clear_current_fixpoint();
        tree.resume();
        let before_resume = shared.domain().tally.propagated();
        let resume_next = tree.take(None).unwrap();
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut node_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut tree,
            shared: &mut shared,
            context: consts.context(&oracle),
            closing: None,
        })
        .run(resume_next);
        let visit::Prepared::Ready {
            node: down_node, ..
        } = prepared.unwrap()
        else {
            panic!("down sibling should be ready");
        };
        let resume_touched = shared.domain().tally.propagated() - before_resume;
        assert_eq!(
            shared.domain().routes.last().copied(),
            Some(record::Route::Resume)
        );
        assert_eq!(resume_touched, 2);

        // 4. Jump to a child of `down_node` (setting x1 <= 0 via Jump): uses root fixpoint, cascades
        //    x1=0 -> x2=1 -> x3=0 WITHOUT touching the 20 background rows!
        let basis = node_lp.keep(basis::Weights::Keep);
        let jump_split = fork::Fork::new(
            down_node,
            branch::Candidate::new(x1, 0),
            basis,
            fork::Child::new(search_bound::Bound::Unknown, None),
            fork::Child::new(search_bound::Bound::Unknown, None),
        );
        let [_, x1_down] = tree.children(&jump_split);
        tree.clear_current_fixpoint();
        tree.push(x1_down);
        let before_jump = shared.domain().tally.propagated();
        let jump_next = tree.take(None).unwrap();
        assert!(matches!(jump_next.approach(), approach::Approach::Jump));
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut node_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut tree,
            shared: &mut shared,
            context: consts.context(&oracle),
            closing: None,
        })
        .run(jump_next);
        let visit::Prepared::Ready {
            domain: jump_domain,
            ..
        } = prepared.unwrap()
        else {
            panic!("jumped child should be ready");
        };
        let jump_touched = shared.domain().tally.propagated() - before_jump;
        assert_eq!(
            shared.domain().routes.last().copied(),
            Some(record::Route::Jump)
        );
        assert!(
            jump_touched < total_nonzeros,
            "jump touched {jump_touched} should be strictly less than full sweep {total_nonzeros}"
        );
        assert_eq!(
            col_interval(&jump_domain, x2),
            Some(domain::Interval::new(1, 1))
        );
        assert_eq!(
            col_interval(&jump_domain, x3),
            Some(domain::Interval::new(0, 0))
        );
    }

    #[test]
    fn clause_repropagation_and_1uip_conflict_are_sound_under_incremental_propagation() {
        // Active conflict block + 20 background rows:
        //   x0, x1, x2, x3 in {0, 1}
        //   r0: x0 + x1 <= 1       (x0 = 1 => x1 = 0)
        //   r1: x0 + x2 <= 1       (x0 = 1 => x2 = 0)
        //   r2: x1 + x2 + x3 >= 1  (x1 = 0, x2 = 0 => x3 = 1)
        //   r3: x1 + x2 - x3 >= 0  (contradicts x1 = 0, x2 = 0, x3 = 1!)
        let mut built = builder::Builder::new();
        let mut cols = Vec::new();
        for _ in 0..4 {
            cols.push(
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap(),
            );
        }
        let mut tag = 0_u32;
        for (terms, range) in [
            (
                vec![(*cols.first().unwrap(), 1), (*cols.get(1).unwrap(), 1)],
                engine_row::Range::AtMost(1),
            ),
            (
                vec![(*cols.first().unwrap(), 1), (*cols.get(2).unwrap(), 1)],
                engine_row::Range::AtMost(1),
            ),
            (
                vec![
                    (*cols.get(1).unwrap(), 1),
                    (*cols.get(2).unwrap(), 1),
                    (*cols.get(3).unwrap(), 1),
                ],
                engine_row::Range::AtLeast(1),
            ),
            (
                vec![
                    (*cols.get(1).unwrap(), 1),
                    (*cols.get(2).unwrap(), 1),
                    (*cols.get(3).unwrap(), -1),
                ],
                engine_row::Range::AtLeast(0),
            ),
        ] {
            built
                .row(
                    terms,
                    range,
                    core_row::Origin::Model(core_row::Tag::new(tag)),
                )
                .unwrap();
            tag += 1;
        }
        add_background_pairs(&mut built, 20, &mut tag);
        let obj = built.objective(vec![(*cols.first().unwrap(), 1)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        let problem = Arc::new(built.build());
        let total_nonzeros = 2 + 2 + 3 + 3 + 20 * 2; // 50 nonzeros
        let form = formulation::Formulation::new(Arc::clone(&problem)).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let x0 = node_lp
            .formulation()
            .column(*cols.first().unwrap())
            .unwrap();

        let oracle = PureOracle::new(Arc::clone(&problem));
        let mut shared = test_shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(level::Id::new(0), level::Position::Last),
            (),
        );
        let mut pool = pool::CutPool::new();
        let store = store::Store::default();
        let weights = work::Weights::default();
        let slice = work::Units::new(200_000);
        let mut cfg = settings::Settings::default();
        cfg.propagation.conflict.clauses = conflict::Learning::On;
        let consts = test_constants(cfg);

        let mut tree = tree::Tree::new(tree::Init {
            level: level::Id::new(0),
            position: level::Position::Last,
            root: node_lp.mark(),
            bound: search_bound::Bound::Unknown,
            chunk: chunk::Chunk::new(&node_lp, weights),
            epoch: core_node::NodeId::epoch_of(level::Id::new(0), 0),
            separators: None,
            local: local::Local::default(),
        });

        // Root visit settles root fixpoint.
        let root_next = tree.take(None).unwrap();
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut node_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut tree,
            shared: &mut shared,
            context: consts.context(&oracle),
            closing: None,
        })
        .run(root_next);
        let visit::Prepared::Ready {
            node: root_node, ..
        } = prepared.unwrap()
        else {
            panic!("root should be ready");
        };
        let _ = solve_lp(&mut node_lp);
        let basis = node_lp.keep(basis::Weights::Keep);
        let split = fork::Fork::new(
            root_node,
            branch::Candidate::new(x0, 0),
            basis,
            fork::Child::new(search_bound::Bound::Unknown, None),
            fork::Child::new(search_bound::Bound::Unknown, None),
        );
        let [up, down] = tree.children(&split);
        let parent_mark = node_lp.mark();
        let hold = node_lp.engine_mut().hold();
        let down_key = down.key();
        tree.push(down);
        tree.dive(up, approach::Sibling::new(down_key, parent_mark, hold));

        // Plunge to x0 >= 1: incremental propagation detects conflict on r3 WITHOUT touching the
        // 20 background rows, AND 1-UIP learns the exact unit clause `x0 <= 0`!
        let before = shared.domain().tally.propagated();
        let up_next = tree.take(None).unwrap();
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut node_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut tree,
            shared: &mut shared,
            context: consts.context(&oracle),
            closing: None,
        })
        .run(up_next);
        assert!(matches!(
            prepared.unwrap(),
            visit::Prepared::Settled(visit::Visited::Pruned)
        ));
        let conflict_touched = shared.domain().tally.propagated() - before;
        assert!(
            conflict_touched < total_nonzeros,
            "conflict propagation touched {conflict_touched} >= full sweep {total_nonzeros}"
        );
        assert_eq!(
            shared
                .domain()
                .pruned
                .get(&record::Site::PropagationEmpty)
                .copied(),
            Some(1)
        );
        // 1-UIP must have learned the exact unit clause `x0 <= 0`!
        assert!(!tree.clauses().is_empty());

        // Also verify `Emptying::propagated` builds a complete VIPR witness over the incremental log.
        let _ = node_lp.undo(parent_mark);
        node_lp
            .tighten(
                &[change::Change::new(x0, bound::Side::Lower, 1)],
                milp_core::lp::trail::Reason::Branch,
                1,
            )
            .unwrap();
        let steering = node_lp.trail().steering();
        let (formulation, engine) = node_lp.parts();
        let start = domain::Domain::read(engine, formulation.map(), steering.clone()).unwrap();
        let prop = propagation::Propagator::new(
            formulation,
            level::Id::new(0),
            weights,
            work::Grain::new(slice, slice),
        )
        .run_sided_changed(engine, &start, &steering, Some(&[x0]));
        let propagation::Propagated::Empty { source, log, .. } = prop else {
            panic!("expected Empty");
        };
        let witness = emptying::Emptying::new(&node_lp).propagated(&log, source, 1);
        assert!(witness.is_some());

        // Now test `propagate_clauses` incremental re-propagation: insert a 2-literal clause
        // `(x0 <= 0 OR x1 <= 0)` on the decoupled problem where clause firing triggers row cascade.
        let (dec_problem, dec_cols) = decoupled_problem();
        let dec_form = formulation::Formulation::new(Arc::clone(&dec_problem)).unwrap();
        let mut dec_lp = lp::NodeLp::new(dec_form);
        let dx0 = dec_lp
            .formulation()
            .column(*dec_cols.first().unwrap())
            .unwrap();
        let dx2 = dec_lp
            .formulation()
            .column(*dec_cols.get(2).unwrap())
            .unwrap();
        let dx3 = dec_lp
            .formulation()
            .column(*dec_cols.get(3).unwrap())
            .unwrap();
        let dec_oracle = PureOracle::new(Arc::clone(&dec_problem));
        let mut dec_shared = test_shared::State::new(
            TestDomain::new(dec_oracle.clone()),
            level::View::new(level::Id::new(0), level::Position::Last),
            (),
        );
        let mut dec_tree = tree::Tree::new(tree::Init {
            level: level::Id::new(0),
            position: level::Position::Last,
            root: dec_lp.mark(),
            bound: search_bound::Bound::Unknown,
            chunk: chunk::Chunk::new(&dec_lp, weights),
            epoch: core_node::NodeId::epoch_of(level::Id::new(0), 0),
            separators: None,
            local: local::Local::default(),
        });
        // Visit root first (records root fixpoint).
        let root_next = dec_tree.take(None).unwrap();
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut dec_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut dec_tree,
            shared: &mut dec_shared,
            context: consts.context(&dec_oracle),
            closing: None,
        })
        .run(root_next);
        let visit::Prepared::Ready {
            node: root_node, ..
        } = prepared.unwrap()
        else {
            panic!("root should be ready");
        };
        let _ = solve_lp(&mut dec_lp);
        let basis = dec_lp.keep(basis::Weights::Keep);
        // Insert clause `(dx0 <= 0 OR dx2 >= 1)`: when plunging on `dx0 >= 1`, pre_propagate_clauses
        // derives `dx2 >= 1`, and incremental row propagation cascades `dx3 <= 0` without scanning
        // the 20 background rows!
        dec_tree.clauses_mut().insert(
            vec![
                literal::Literal::new(dx0, bound::Side::Upper, 0),
                literal::Literal::new(dx2, bound::Side::Lower, 1),
            ],
            literal::Scope::Global,
            &std::collections::BTreeSet::new(),
        );
        let split = fork::Fork::new(
            root_node,
            branch::Candidate::new(dx0, 0),
            basis,
            fork::Child::new(search_bound::Bound::Unknown, None),
            fork::Child::new(search_bound::Bound::Unknown, None),
        );
        let [up, down] = dec_tree.children(&split);
        let mark = dec_lp.mark();
        let hold = dec_lp.engine_mut().hold();
        let down_key = down.key();
        dec_tree.push(down);
        dec_tree.dive(up, approach::Sibling::new(down_key, mark, hold));

        let before_clause_visit = dec_shared.domain().tally.propagated();
        let up_next = dec_tree.take(None).unwrap();
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut dec_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut dec_tree,
            shared: &mut dec_shared,
            context: consts.context(&dec_oracle),
            closing: None,
        })
        .run(up_next);
        let visit::Prepared::Ready { domain: dom, .. } = prepared.unwrap() else {
            panic!("child should be ready");
        };
        let after_clause_visit = dec_shared.domain().tally.propagated() - before_clause_visit;
        assert!(after_clause_visit < 46);
        assert_eq!(col_interval(&dom, dx2), Some(domain::Interval::new(1, 1)));
        assert_eq!(col_interval(&dom, dx3), Some(domain::Interval::new(0, 0)));
    }

    #[test]
    fn rounding_dive_with_seeded_fixpoint_reduces_propagation_and_restores_lp() {
        // Odd cycle (3 binary vars: x0+x1>=1, x1+x2>=1, x0+x2>=1; LP optimum is (0.5, 0.5, 0.5),
        // integer optimum is 2) plus 20 untouched background rows (40 nonzeros).
        let mut built = builder::Builder::new();
        let mut cyc = Vec::new();
        for _ in 0..3 {
            cyc.push(
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap(),
            );
        }
        let mut tag = 0_u32;
        for (terms, range) in [
            (
                vec![(*cyc.first().unwrap(), 1), (*cyc.get(1).unwrap(), 1)],
                engine_row::Range::AtLeast(1),
            ),
            (
                vec![(*cyc.get(1).unwrap(), 1), (*cyc.get(2).unwrap(), 1)],
                engine_row::Range::AtLeast(1),
            ),
            (
                vec![(*cyc.first().unwrap(), 1), (*cyc.get(2).unwrap(), 1)],
                engine_row::Range::AtLeast(1),
            ),
        ] {
            built
                .row(
                    terms,
                    range,
                    core_row::Origin::Model(core_row::Tag::new(tag)),
                )
                .unwrap();
            tag += 1;
        }
        add_background_pairs(&mut built, 20, &mut tag);
        let obj = built
            .objective(cyc.iter().map(|&c| (c, 1)).collect())
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();

        let problem = Arc::new(built.build());
        let form = formulation::Formulation::new(Arc::clone(&problem)).unwrap();
        let mut node_lp = lp::NodeLp::new(form);
        let oracle = PureOracle::new(Arc::clone(&problem));
        let mut shared = test_shared::State::new(
            TestDomain::new(oracle.clone()),
            level::View::new(level::Id::new(0), level::Position::Last),
            (),
        );
        let mut pool = pool::CutPool::new();
        let store = store::Store::default();
        let weights = work::Weights::default();
        let consts = test_constants(settings::Settings::default());
        let mut tree = tree::Tree::new(tree::Init {
            level: level::Id::new(0),
            position: level::Position::Last,
            root: node_lp.mark(),
            bound: search_bound::Bound::At(value::Value::from(2)),
            chunk: chunk::Chunk::new(&node_lp, weights),
            epoch: core_node::NodeId::epoch_of(level::Id::new(0), 0),
            separators: None,
            local: local::Local::default(),
        });

        // Visit root so `tree.current_fixpoint()` is populated.
        let root_next = tree.take(None).unwrap();
        let (prepared, _) = visit::Visit::new(visit::Request {
            lp: &mut node_lp,
            pool: &mut pool,
            store: &store,
            tree: &mut tree,
            shared: &mut shared,
            context: consts.context(&oracle),
            closing: None,
        })
        .run(root_next);
        let visit::Prepared::Ready {
            node: root_node, ..
        } = prepared.unwrap()
        else {
            panic!("root should be ready");
        };
        let vertex = solve_lp(&mut node_lp);
        assert!(!vertex.integral(node_lp.formulation().map()));
        assert!(tree.current_fixpoint().is_some());

        let before_dive = shared.domain().tally.propagated();
        let (rows, _) =
            heuristic::Dive::new(&mut node_lp, &mut shared, None, consts.context(&oracle))
                .with_fixpoint(tree.current_fixpoint())
                .attempt(&root_node, &vertex, &mut tree, Some(1), settle::Pass::First);
        rows.unwrap();
        let dive_touched = shared.domain().tally.propagated() - before_dive;

        assert_eq!(
            core_shared::Shared::value(&shared),
            Some(value::Value::from(2))
        );
        assert!(node_lp.consistent());
        // Full sweep of a single dive step would touch 46 nonzeros; incremental touches only incident
        // cycle rows!
        assert!(
            dive_touched < 46,
            "seeded rounding dive touched {dive_touched}, expected < 46"
        );
    }

    #[test]
    fn search_with_incremental_propagation_matches_enumerator_and_is_prefix_deterministic() {
        let solve = |problem: Arc<problem::MipProblem>| -> (Option<Vec<i128>>, u64) {
            let oracle = PureOracle::new(Arc::clone(&problem));
            let given = oracle.clone();
            let form_prob = Arc::clone(&problem);
            let form = move || {
                Ok(method::Formed::Ready(
                    Arc::clone(&form_prob),
                    given.clone(),
                    method::Read::default(),
                ))
            };
            let slice = work::Units::new(200_000);
            let cfg = settings::Settings {
                propagation: settings::Propagation {
                    conflict: conflict::Settings {
                        clauses: conflict::Learning::On,
                        ..conflict::Settings::default()
                    },
                    ..settings::Propagation::default()
                },
                ..settings::Settings::default()
            };
            let mut core = tree::Search::new(form, test_constants(cfg));
            let level_count = problem.objectives().levels().count();
            let last = level_count.saturating_sub(1);
            let pos = |idx| {
                if idx == last {
                    level::Position::Last
                } else {
                    level::Position::Earlier
                }
            };
            let mut shared = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(0), pos(0)),
                (),
            );
            let mut found = true;
            for idx in 0..level_count {
                loop {
                    match method::Method::advance(&mut core, &mut shared, slice).unwrap() {
                        method::Progress::Working { .. } => {}
                        method::Progress::Finished { .. } => break,
                        method::Progress::Stopped { .. } => panic!("unexpected stop"),
                    }
                }
                let Some(val) =
                    core_shared::Shared::value(&shared).and_then(value::Value::integral)
                else {
                    found = false;
                    break;
                };
                if idx + 1 < level_count {
                    shared.hold(hold::Hold::new(
                        level::Id::new(idx as u32),
                        value::Value::from(val),
                    ));
                    shared.switch(level::View::new(
                        level::Id::new((idx + 1) as u32),
                        pos(idx + 1),
                    ));
                }
            }
            let values = found.then(|| {
                let pt = shared.incumbent().unwrap().witness();
                (0..level_count)
                    .map(|idx| oracle.level_value(pt, level::Id::new(idx as u32)))
                    .collect()
            });
            (values, shared.domain().tally.propagated())
        };

        let mut tested = 0_u64;
        for seed in 0..80 {
            let drawn = mixed::Mixed::draw(seed);
            let Some(problem) = drawn.problem() else {
                continue;
            };
            let problem = Arc::new(problem);
            let expected = enumerator::Enumerator::new(&drawn).best();
            let (first_val, first_prop) = solve(Arc::clone(&problem));
            let (second_val, second_prop) = solve(problem);
            assert_eq!(first_val, expected, "seed {seed}");
            assert_eq!(first_val, second_val, "seed {seed} value determinism");
            assert_eq!(
                first_prop, second_prop,
                "seed {seed} propagation determinism"
            );
            tested += 1;
            if tested >= 30 {
                break;
            }
        }
        assert!(tested >= 30);
    }

    #[test]
    fn stored_tightening_triggers_follow_up_row_propagation_and_preserves_fixpoint_soundness() {
        // Build a reverse-ordered 6-step binary implication chain b5=0 => b4=0 => ... => b0=0
        // (row 0: b0 - b1 <= 0, ..., row 4: b4 - b5 <= 0) so row propagation's 4-pass limit stops
        // after tightening b1 <= 0, leaving b0 open; stored propagation completes b1=0 => b0=0 and
        // follow-up row propagation immediately tightens the downstream row 10*b0 + y >= 6.
        let build = |y_upper: i64| -> Arc<problem::MipProblem> {
            let mut built = builder::Builder::new();
            let bs: Vec<core_column::Id> = (0..6)
                .map(|_| {
                    built
                        .column(
                            engine_column::Bounds::new(0, 1).unwrap(),
                            core_column::Integrality::Integer,
                        )
                        .unwrap()
                })
                .collect();
            let y = built
                .column(
                    engine_column::Bounds::new(0, y_upper).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            // Downstream non-binary row first (row 0) so row prop needs another pass after b0 moves.
            built
                .row(
                    vec![(*bs.first().unwrap(), 10), (y, 1)],
                    engine_row::Range::AtLeast(6),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            for idx in 0..5 {
                built
                    .row(
                        vec![(*bs.get(idx).unwrap(), 1), (*bs.get(idx + 1).unwrap(), -1)],
                        engine_row::Range::AtMost(0),
                        core_row::Origin::Model(core_row::Tag::new((idx + 1) as u32)),
                    )
                    .unwrap();
            }
            let obj = built.objective(vec![(y, 1)]).unwrap();
            built
                .level(level::Level::new(
                    obj,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();
            Arc::new(built.build())
        };

        let run_branch = |y_upper: i64| {
            let problem = build(y_upper);
            let oracle = PureOracle::new(Arc::clone(&problem));
            let mut node_lp = lp::NodeLp::new(formulation::Formulation::new(problem).unwrap());
            let boxes = boxes::Boxes::read(&node_lp, &[]).unwrap();
            let store = store::Pass::new(node_lp.formulation().problem(), &boxes).run();
            assert!(!store.implications().is_empty());

            let cfg = settings::Settings {
                propagation: settings::Propagation {
                    store: propagate::Settings {
                        implications: propagate::Switch::On,
                        cliques: propagate::Switch::On,
                        level: propagate::Mode::Level,
                        build: propagate::Build::Tree,
                        ..propagate::Settings::default()
                    },
                    ..settings::Propagation::default()
                },
                ..settings::Settings::default()
            };
            let consts = test_constants(cfg);
            let weights = consts.weights();
            let mut pool = pool::CutPool::new();
            let mut shared = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(0), level::Position::Last),
                (),
            );
            let mut tree = tree::Tree::new(tree::Init {
                level: level::Id::new(0),
                position: level::Position::Last,
                root: node_lp.mark(),
                bound: search_bound::Bound::At(value::Value::from(0)),
                chunk: chunk::Chunk::new(&node_lp, weights),
                epoch: core_node::NodeId::epoch_of(level::Id::new(0), 0),
                separators: None,
                local: local::Local::default(),
            });

            // Visit root so root fixpoint is established.
            let root_next = tree.take(None).unwrap();
            let (prepared, _) = visit::Visit::new(visit::Request {
                lp: &mut node_lp,
                pool: &mut pool,
                store: &store,
                tree: &mut tree,
                shared: &mut shared,
                context: consts.context(&oracle),
                closing: None,
            })
            .run(root_next);
            let visit::Prepared::Ready {
                node: root_node, ..
            } = prepared.unwrap()
            else {
                panic!("root should be ready");
            };
            assert!(tree.current_fixpoint().is_some());

            // Solve root LP, branch b5 into up (b5 >= 1) and down (b5 <= 0), and dive to down.
            let _ = solve_lp(&mut node_lp);
            let basis = node_lp.keep(basis::Weights::Keep);
            let b5 = node_lp
                .formulation()
                .column(core_column::Id::new(5))
                .unwrap();
            let split = fork::Fork::new(
                root_node,
                branch::Candidate::new(b5, 0),
                basis,
                fork::Child::new(search_bound::Bound::Unknown, None),
                fork::Child::new(search_bound::Bound::Unknown, None),
            );
            let [up, down] = tree.children(&split);
            let parent_mark = node_lp.mark();
            let hold = node_lp.engine_mut().hold();
            let up_key = up.key();
            tree.push(up);
            tree.dive(down, approach::Sibling::new(up_key, parent_mark, hold));
            let down_next = tree.take(None).unwrap();
            let (down_prepared, _) = visit::Visit::new(visit::Request {
                lp: &mut node_lp,
                pool: &mut pool,
                store: &store,
                tree: &mut tree,
                shared: &mut shared,
                context: consts.context(&oracle),
                closing: None,
            })
            .run(down_next);

            let y = node_lp
                .formulation()
                .column(core_column::Id::new(6))
                .unwrap();
            (down_prepared.unwrap(), node_lp, y, tree.current_fixpoint())
        };

        // Variant 1: y in [0, 10] -> row propagation truncates after 4 passes, Stored finishes
        // b1 => b0 = 0, and follow-up row propagation immediately tightens y >= 6. Because initial
        // row propagation truncated, `fixpoint` is cleared (`None`) so no descendant assumes a stale
        // fixpoint.
        let (prepared, node_lp, y, fixpoint) = run_branch(10);
        let visit::Prepared::Ready { domain, .. } = prepared else {
            panic!("y in [0, 10] should stay ready");
        };
        assert_eq!(domain.of(y), Some(domain::Interval::new(6, 10)));
        assert!(node_lp.consistent());
        assert!(fixpoint.is_none());

        // Variant 2: y in [0, 5] -> Stored finishes b1=>b0=0 and follow-up row prop prunes immediately.
        let (prepared, _, _, _) = run_branch(5);
        assert!(matches!(
            prepared,
            visit::Prepared::Settled(visit::Visited::Pruned)
        ));
    }

    #[test]
    fn stored_build_tree_and_mode_level_solves_mixed_mips_and_preserves_prefix_determinism() {
        let run_with_limit = |problem: Arc<problem::MipProblem>,
                              limit: work::Limit,
                              prop_grain: work::Units|
         -> (Option<i128>, u64, u64, bool) {
            let oracle = PureOracle::new(Arc::clone(&problem));
            let given = oracle.clone();
            let form_prob = Arc::clone(&problem);
            let form = move || {
                Ok(method::Formed::Ready(
                    Arc::clone(&form_prob),
                    given.clone(),
                    method::Read::default(),
                ))
            };
            let cfg = settings::Settings {
                propagation: settings::Propagation {
                    store: propagate::Settings {
                        implications: propagate::Switch::On,
                        cliques: propagate::Switch::On,
                        level: propagate::Mode::Level,
                        build: propagate::Build::Tree,
                        ..propagate::Settings::default()
                    },
                    conflict: conflict::Settings {
                        clauses: conflict::Learning::On,
                        ..conflict::Settings::default()
                    },
                    ..settings::Propagation::default()
                },
                ..settings::Settings::default()
            };
            let consts = constants::Constants::new(
                families::Families::of(families::Mode::Off),
                gomory::settings::Settings::default(),
                cut_settings::Settings::default(),
                cfg,
                work::Weights::default(),
                work::Grain::new(work::Units::new(100_000), prop_grain),
                net::SafetyNet::Off,
            );
            let mut core = tree::Search::new(form, consts);
            let mut shared = test_shared::State::new(
                TestDomain::new(oracle.clone()),
                level::View::new(level::Id::new(0), level::Position::Last),
                (),
            )
            .with_job(job::Job::new(limit, None));
            let slice = work::Units::new(20_000);
            let mut stopped = false;
            loop {
                match method::Method::advance(&mut core, &mut shared, slice).unwrap() {
                    method::Progress::Working { .. } => {}
                    method::Progress::Finished { .. } => break,
                    method::Progress::Stopped { .. } => {
                        stopped = true;
                        break;
                    }
                }
            }
            let val = core_shared::Shared::value(&shared).and_then(value::Value::integral);
            let tally = shared.domain().tally;
            (val, tally.stored(), tally.given(), stopped)
        };

        // 1. Exact agreement against enumerator across 40 mixed binary/clique MIPs under normal and
        //    zero row-prop grain (forcing stored cliques/implications to drive deductions directly).
        let mut total_stored = 0_u64;
        let mut total_given = 0_u64;
        let mut tested = 0_u64;
        for seed in 0..300 {
            let drawn = mixed::Mixed::draw(seed);
            if drawn.objectives.len() != 1 {
                continue;
            }
            let Some(problem) = drawn.problem() else {
                continue;
            };
            let problem = Arc::new(problem);
            let expected = enumerator::Enumerator::new(&drawn)
                .best()
                .and_then(|vals| vals.first().copied());
            for grain in [work::Units::new(10_000), work::Units::new(0)] {
                let (val, stored, given, stopped) =
                    run_with_limit(Arc::clone(&problem), work::Limit::Off, grain);
                assert!(!stopped, "seed {seed} grain {grain:?} should finish");
                assert_eq!(
                    val, expected,
                    "seed {seed} grain {grain:?} optimum mismatch"
                );
                total_stored += stored;
                total_given += given;
            }
            tested += 1;
            if tested >= 40 {
                break;
            }
        }
        assert!(tested >= 40);
        assert!(total_stored > 0, "expected non-zero stored reads");
        assert!(total_given > 0, "expected non-zero stored tightenings");

        // 2. Prefix determinism under doubling work budgets on a branching clique/implication MIP.
        let mut built = builder::Builder::new();
        let n = 10_usize;
        let cols: Vec<core_column::Id> = (0..n)
            .map(|_| {
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap()
            })
            .collect();
        let mut r = 0_u32;
        for i in 0..n {
            let j = (i + 1) % n;
            let k = (i + 2) % n;
            built
                .row(
                    vec![
                        (*cols.get(i).unwrap(), 3),
                        (*cols.get(j).unwrap(), 3),
                        (*cols.get(k).unwrap(), 2),
                    ],
                    engine_row::Range::AtMost(4),
                    core_row::Origin::Model(core_row::Tag::new(r)),
                )
                .unwrap();
            r += 1;
        }
        built
            .row(
                cols.iter().map(|&c| (c, 1)).collect(),
                engine_row::Range::AtLeast(3),
                core_row::Origin::Model(core_row::Tag::new(r)),
            )
            .unwrap();
        let obj = built
            .objective(
                cols.iter()
                    .enumerate()
                    .map(|(i, &c)| (c, 5 + ((i as i64 * 7) % 11)))
                    .collect(),
            )
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let clique_prob = Arc::new(built.build());
        let default_grain = work::Units::new(10_000);
        let (full_val, full_stored, full_given, full_stopped) =
            run_with_limit(Arc::clone(&clique_prob), work::Limit::Off, default_grain);
        assert!(!full_stopped);
        assert!(full_val.is_some());

        for budget in [20_000_u64, 40_000, 80_000, 160_000, 320_000] {
            let limit = work::Limit::At(work::Units::new(budget));
            let first = run_with_limit(Arc::clone(&clique_prob), limit, default_grain);
            let second = run_with_limit(Arc::clone(&clique_prob), limit, default_grain);
            assert_eq!(first, second, "budget {budget} must be deterministic");
            if !first.3 {
                assert_eq!(first.0, full_val, "budget {budget} optimum mismatch");
                assert_eq!(first.1, full_stored, "budget {budget} stored mismatch");
                assert_eq!(first.2, full_given, "budget {budget} given mismatch");
            }
        }
    }

    #[test]
    fn build_after_skips_store_on_tiny_trees_and_builds_lazily_past_threshold() {
        let run_after = |problem: Arc<problem::MipProblem>, threshold: u32, limit: work::Limit| {
            let oracle = PureOracle::new(Arc::clone(&problem));
            let given = oracle.clone();
            let form_prob = Arc::clone(&problem);
            let form = move || {
                Ok(method::Formed::Ready(
                    Arc::clone(&form_prob),
                    given.clone(),
                    method::Read::default(),
                ))
            };
            let cfg = settings::Settings {
                propagation: settings::Propagation {
                    store: propagate::Settings {
                        implications: propagate::Switch::On,
                        cliques: propagate::Switch::On,
                        level: propagate::Mode::Level,
                        build: propagate::Build::After(threshold),
                        ..propagate::Settings::default()
                    },
                    ..settings::Propagation::default()
                },
                ..settings::Settings::default()
            };
            let slice = work::Units::new(10_000);
            let mut core = tree::Search::new(
                form,
                constants::Constants::new(
                    families::Families::of(families::Mode::Off),
                    milp_core::cut::gomory::settings::Settings::default(),
                    milp_core::cut::settings::Settings::default(),
                    cfg,
                    work::Weights::default(),
                    work::Grain::new(slice, slice),
                    net::SafetyNet::Off,
                ),
            );
            let mut shared = test_shared::State::new(
                TestDomain::new(oracle),
                level::View::new(level::Id::new(0), level::Position::Last),
                (),
            )
            .with_job(job::Job::new(limit, None));
            let mut stopped = false;
            for _ in 0..10_000 {
                match method::Method::advance(&mut core, &mut shared, slice).unwrap() {
                    method::Progress::Working { .. } => {}
                    method::Progress::Finished { .. } => break,
                    method::Progress::Stopped { .. } => {
                        stopped = true;
                        break;
                    }
                }
            }
            let val = core_shared::Shared::value(&shared).and_then(value::Value::integral);
            let tally = shared.domain().tally;
            (val, tally.stored(), tally.nodes(), stopped)
        };

        // 1. On tiny mixed problems that close in < 8 nodes, Build::After(8) skips building the store.
        let mut skipped_count = 0;
        for seed in 0..40_u64 {
            let drawn = milp_core::testing::mixed::Mixed::draw(seed);
            if drawn.objectives.len() != 1 {
                continue;
            }
            let Some(problem) = drawn.problem().map(Arc::new) else {
                continue;
            };
            let expected = enumerator::Enumerator::new(&drawn)
                .best()
                .and_then(|vals| vals.first().copied());
            let (val, stored, nodes, stopped) = run_after(problem, 8, work::Limit::Off);
            assert!(!stopped);
            assert_eq!(val, expected, "seed {seed}");
            if nodes < 8 {
                assert_eq!(
                    stored, 0,
                    "seed {seed} closed in {nodes} < 8 nodes and must skip store build"
                );
                skipped_count += 1;
            }
        }
        assert!(
            skipped_count > 0,
            "expected tiny trees closing in < 8 nodes"
        );

        // 2. On a branching clique/implication problem that opens >= 4 nodes, Build::After(2) builds
        // the store lazily once 2 tree nodes have been processed, matches exact optimum, and is prefix
        // deterministic.
        let mut built = builder::Builder::new();
        let n = 16_usize;
        let cols: Vec<core_column::Id> = (0..n)
            .map(|_| {
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap()
            })
            .collect();
        let mut r = 0_u32;
        for i in 0..n {
            let j = (i + 1) % n;
            let k = (i + 2) % n;
            built
                .row(
                    vec![
                        (*cols.get(i).unwrap(), 3),
                        (*cols.get(j).unwrap(), 3),
                        (*cols.get(k).unwrap(), 2),
                    ],
                    engine_row::Range::AtMost(4),
                    core_row::Origin::Model(core_row::Tag::new(r)),
                )
                .unwrap();
            r += 1;
        }
        built
            .row(
                cols.iter().map(|&c| (c, 1)).collect(),
                engine_row::Range::AtLeast(5),
                core_row::Origin::Model(core_row::Tag::new(r)),
            )
            .unwrap();
        let obj = built
            .objective(
                cols.iter()
                    .enumerate()
                    .map(|(i, &c)| (c, 5 + ((i as i64 * 7) % 11)))
                    .collect(),
            )
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let clique_prob = Arc::new(built.build());
        let (full_val, full_stored, full_nodes, full_stopped) =
            run_after(Arc::clone(&clique_prob), 2, work::Limit::Off);
        assert!(!full_stopped);
        assert!(full_val.is_some());
        assert!(full_nodes >= 2);
        assert!(
            full_stored > 0,
            "expected lazy store build after >= 2 nodes (nodes={full_nodes})"
        );

        for budget in [20_000_u64, 40_000, 80_000, 160_000] {
            let limit = work::Limit::At(work::Units::new(budget));
            let first = run_after(Arc::clone(&clique_prob), 2, limit);
            let second = run_after(Arc::clone(&clique_prob), 2, limit);
            assert_eq!(first, second, "budget {budget} must be deterministic");
        }
    }

    #[test]
    fn opening_exits_preparation_cleanly_under_work_cap() {
        let mut built = builder::Builder::new();
        let cols: Vec<_> = (0..10)
            .map(|_| {
                built
                    .column(
                        engine_column::Bounds::new(0, 1).unwrap(),
                        core_column::Integrality::Integer,
                    )
                    .unwrap()
            })
            .collect();
        for i in 0..8 {
            built
                .row(
                    vec![
                        (*cols.get(i).unwrap(), 2),
                        (*cols.get((i + 1) % 10).unwrap(), 2),
                        (*cols.get((i + 2) % 10).unwrap(), 2),
                    ],
                    engine_row::Range::AtMost(3),
                    core_row::Origin::Model(core_row::Tag::new(i as u32)),
                )
                .unwrap();
        }
        let obj = built
            .objective(cols.iter().map(|&c| (c, -1)).collect())
            .unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let prob = Arc::new(built.build());
        let oracle = PureOracle::new(Arc::clone(&prob));
        let given = oracle.clone();
        let form_prob = Arc::clone(&prob);
        let form = move || {
            Ok(method::Formed::Ready(
                Arc::clone(&form_prob),
                given.clone(),
                method::Read::default(),
            ))
        };

        let cuts = cut_settings::Settings {
            work_cap: cut_settings::WorkCap::Multiple {
                multiple: 0,
                floor: work::Units::new(1),
            },
            ..cut_settings::Settings::default()
        };
        let slice = work::Units::new(1_000);
        let mut core = tree::Search::new(
            form,
            constants::Constants::new(
                families::Families::of(families::Mode::On),
                milp_core::cut::gomory::settings::Settings::default(),
                cuts,
                settings::Settings::default(),
                work::Weights::default(),
                work::Grain::new(work::Units::new(1), work::Units::new(1)),
                net::SafetyNet::Off,
            ),
        );
        let mut shared = test_shared::State::new(
            TestDomain::new(oracle),
            level::View::new(level::Id::new(0), level::Position::Last),
            (),
        );
        let mut ended = false;
        for _ in 0..20_000 {
            match method::Method::advance(&mut core, &mut shared, slice).unwrap() {
                method::Progress::Working { .. } => {}
                method::Progress::Finished { .. } => {
                    ended = true;
                    break;
                }
                method::Progress::Stopped { .. } => panic!("unexpected stop"),
            }
        }
        assert!(ended);
        assert!(core_shared::Shared::value(&shared).is_some());
    }

    #[test]
    fn unproved_or_undecided_exhausted_leaf_stays_stuck_and_preserves_lp_bound() {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Reply {
            UnprovedRank(i128),
            Undecided,
        }

        #[derive(Clone)]
        struct LeafOracle {
            reply: Reply,
        }

        impl acceptor::Acceptor for LeafOracle {
            type Witness = point::Point;

            fn accept(
                &self,
                point: &point::Point,
                _meter: &mut work::Meter,
            ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
                match self.reply {
                    Reply::UnprovedRank(v) => Ok(proof::Accepted::unproved(
                        point.clone(),
                        solution::Rank::new(vec![value::Value::from(v)], Vec::new()),
                    )),
                    Reply::Undecided => Err(acceptor::Refusal::undecided()),
                }
            }

            fn rank(&self, witness: &point::Point) -> solution::Rank {
                let v = match self.reply {
                    Reply::UnprovedRank(v) => v,
                    Reply::Undecided => 20,
                };
                let _ = witness;
                solution::Rank::new(vec![value::Value::from(v)], Vec::new())
            }
        }

        impl hold::HoldLowering for LeafOracle {
            fn hold(
                &self,
                _level: level::Id,
                _value: i128,
            ) -> Result<hold::Effect, invariant::Error> {
                Ok(hold::Effect::new(Vec::new(), Vec::new()))
            }

            fn cap(
                &self,
                _level: level::Id,
                _value: i128,
            ) -> Result<hold::Effect, invariant::Error> {
                Ok(hold::Effect::new(Vec::new(), Vec::new()))
            }

            fn support(&self, _level: level::Id) -> (Vec<core_column::Id>, Vec<core_row::Id>) {
                (Vec::new(), Vec::new())
            }
        }

        impl milp_core::cut::base::BaseSource for LeafOracle {}
        impl space::Space for LeafOracle {}

        #[derive(Clone)]
        struct LeafDomain {
            counters: record::Counters,
        }

        impl record::Recorder for LeafDomain {
            fn count(&mut self, _tally: milp_core::control::tally::Tally) {}
            fn time(&mut self, _span: record::Span) {}
            fn event(&mut self, _event: record::Event) {}
        }

        impl test_shared::Domain for LeafDomain {
            type Witness = point::Point;
            type Rank = solution::Rank;
            type Method = ();

            fn rank(&self, witness: &point::Point, _level: level::Id) -> Option<solution::Rank> {
                let _ = witness;
                Some(solution::Rank::new(
                    vec![value::Value::from(20)],
                    Vec::new(),
                ))
            }

            fn value(&self, rank: &solution::Rank) -> value::Value {
                rank.value().unwrap_or(value::Value::from(i128::MAX))
            }

            fn counters(&self) -> &record::Counters {
                &self.counters
            }

            fn switched(&mut self, _level: level::View) {}
            fn found(&mut self, _by: (), _level: level::Id, _value: value::Value) {}
            fn proved(&mut self, _level: level::Id, _bound: proof::Proven) {}
            fn fixed(&mut self, _level: level::Id, _change: core_change::Change) {}
        }

        let mut built = builder::Builder::new();
        let x = built
            .column(
                milp_simplex::column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        built
            .row(
                vec![(x, 2)],
                milp_simplex::row::Range::AtLeast(1),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        let obj = built.objective(vec![(x, 10)]).unwrap();
        built
            .level(level::Level::new(
                obj,
                0,
                None,
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .unwrap();
        let problem = Arc::new(built.build());

        for reply in [Reply::UnprovedRank(20), Reply::Undecided] {
            let oracle = LeafOracle { reply };
            let form_prob = Arc::clone(&problem);
            let given = oracle.clone();
            let form = move || {
                Ok(method::Formed::Ready(
                    Arc::clone(&form_prob),
                    given.clone(),
                    method::Read::default(),
                ))
            };
            let mut core = tree::Search::new(
                form,
                constants::Constants::new(
                    families::Families::of(families::Mode::Off),
                    milp_core::cut::gomory::settings::Settings::default(),
                    cut_settings::Settings::default(),
                    settings::Settings::default(),
                    work::Weights::default(),
                    work::Grain::new(work::Units::new(10_000), work::Units::new(1_000)),
                    net::SafetyNet::Off,
                ),
            );
            let mut shared = test_shared::State::new(
                LeafDomain {
                    counters: record::Counters::default(),
                },
                level::View::new(level::Id::new(0), level::Position::Last),
                (),
            );
            let mut ended = false;
            for _ in 0..1_000 {
                match method::Method::advance(&mut core, &mut shared, work::Units::new(50_000))
                    .unwrap()
                {
                    method::Progress::Working { .. } => {}
                    method::Progress::Finished { .. } => {
                        ended = true;
                        break;
                    }
                    method::Progress::Stopped { .. } => panic!("unexpected stop"),
                }
            }
            assert!(ended);
            assert_eq!(
                core_shared::Shared::bound(&shared),
                Some(proof::Proven::Bound(value::Value::from(10)))
            );
            match reply {
                Reply::UnprovedRank(v) => assert_eq!(
                    core_shared::Shared::value(&shared),
                    Some(value::Value::from(v))
                ),
                Reply::Undecided => assert_eq!(core_shared::Shared::value(&shared), None),
            }
        }
    }
}
