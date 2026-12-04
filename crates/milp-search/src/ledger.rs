//! Deterministic solve tracing (`Ledger`), caller hooks (`Hook`, `Rooted`), counters, root
//! bounds, timing spans, and caller-labeled solve traces ([`trace`]).

pub mod counters {
    //! Deterministic solver event counters (`Counters`).

    use milp_core::cut;
    use milp_core::space::{record, shared};

    use crate::ledger::{incumbents, shape};
    use crate::portfolio::method;

    /// Deterministic event counters accumulated across a solve (nodes, pivots, probes, dives,
    /// pumps, fixings, incumbents, cuts, root chunks, refactorizations, and tree shape).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Counters {
        nodes: u64,
        pivots: u64,
        warm_nodes: u64,
        warm_pivots: u64,
        probes: u64,
        probe_pivots: u64,
        probe_yields: u64,
        dives: u64,
        dive_pivots: u64,
        dive_incumbents: u64,
        pumps: u64,
        pump_pivots: u64,
        fixings: u64,
        resumes: u64,
        fallbacks: u64,
        incumbents: incumbents::Incumbents,
        cuts: cut::Cuts,
        openings: u64,
        root_chunks: u64,
        root_pivots: u64,
        resumed_rounds: u64,
        refactors: u64,
        shape: shape::Shape,
    }

    impl Counters {
        /// Returns total branch-and-bound nodes solved.
        pub fn nodes(&self) -> u64 {
            self.nodes
        }

        /// Returns total LP basis refactorizations performed.
        pub fn refactors(&self) -> u64 {
            self.refactors
        }

        /// Returns total simplex pivots performed across node LP solves.
        pub fn pivots(&self) -> u64 {
            self.pivots
        }

        /// Returns nodes solved starting from their parent's warm basis.
        pub fn warm_nodes(&self) -> u64 {
            self.warm_nodes
        }

        /// Returns simplex pivots spent on warm-started node solves.
        pub fn warm_pivots(&self) -> u64 {
            self.warm_pivots
        }

        /// Returns strong-branching child LP probe solves.
        pub fn probes(&self) -> u64 {
            self.probes
        }

        /// Returns simplex pivots spent on strong-branching probes.
        pub fn probe_pivots(&self) -> u64 {
            self.probe_pivots
        }

        /// Returns slice yields triggered while probing strong-branching candidates.
        pub fn probe_yields(&self) -> u64 {
            self.probe_yields
        }

        /// Returns rounding dives executed.
        pub fn dives(&self) -> u64 {
            self.dives
        }

        /// Returns simplex pivots spent inside rounding dives.
        pub fn dive_pivots(&self) -> u64 {
            self.dive_pivots
        }

        /// Returns rounding dives that improved the incumbent.
        pub fn dive_incumbents(&self) -> u64 {
            self.dive_incumbents
        }

        /// Returns root feasibility pump executions.
        pub fn pumps(&self) -> u64 {
            self.pumps
        }

        /// Returns simplex pivots spent inside root feasibility pump LPs.
        pub fn pump_pivots(&self) -> u64 {
            self.pump_pivots
        }

        /// Returns column bounds tightened by reduced-cost fixing.
        pub fn fixings(&self) -> u64 {
            self.fixings
        }

        /// Returns sibling arrivals that resumed their parent's held LP state.
        pub fn resumes(&self) -> u64 {
            self.resumes
        }

        /// Returns sibling arrivals that fell back to jumping from the root.
        pub fn fallbacks(&self) -> u64 {
            self.fallbacks
        }

        /// Returns per-method incumbent improvement counts.
        pub fn incumbents(&self) -> incumbents::Incumbents {
            self.incumbents
        }

        /// Returns cutting-plane round and family counts.
        pub fn cuts(&self) -> cut::Cuts {
            self.cuts
        }

        /// Returns levels whose root LP was opened.
        pub fn openings(&self) -> u64 {
            self.openings
        }

        /// Returns chunked root LP solve steps.
        pub fn root_chunks(&self) -> u64 {
            self.root_chunks
        }

        /// Returns simplex pivots spent solving root LP chunks.
        pub fn root_pivots(&self) -> u64 {
            self.root_pivots
        }

        /// Returns root cut rounds resumed across slice boundaries.
        pub fn resumed_rounds(&self) -> u64 {
            self.resumed_rounds
        }

        /// Returns measurement-only search tree shape histograms.
        pub fn shape(&self) -> shape::Shape {
            self.shape
        }

        pub(crate) fn pruned(self, prune: record::Prune) -> Counters {
            Counters {
                shape: self.shape.pruned(prune),
                ..self
            }
        }

        pub(crate) fn strong_fixed(self, count: u64, depth: u32) -> Counters {
            Counters {
                shape: self.shape.strong_fixed(count, depth),
                ..self
            }
        }

        pub(crate) fn probed(self, units: u64, depth: u32) -> Counters {
            Counters {
                shape: self.shape.probed(units, depth),
                ..self
            }
        }

        pub(crate) fn open(self) -> Counters {
            Counters {
                openings: self.openings.saturating_add(1),
                ..self
            }
        }

        pub(crate) fn chunk(self, pivots: u64) -> Counters {
            Counters {
                root_chunks: self.root_chunks.saturating_add(1),
                root_pivots: self.root_pivots.saturating_add(pivots),
                ..self
            }
        }

        pub(crate) fn resumed(self) -> Counters {
            Counters {
                resumed_rounds: self.resumed_rounds.saturating_add(1),
                ..self
            }
        }

        pub(crate) fn cut(self, cuts: cut::Cuts) -> Counters {
            Counters {
                cuts: self.cuts.add(cuts),
                ..self
            }
        }

        pub(crate) fn node(self, pivots: u64, warmth: record::Warmth, depth: u32) -> Counters {
            let warm = match warmth {
                record::Warmth::Root => 0,
                record::Warmth::Warm => 1,
            };

            Counters {
                nodes: self.nodes.saturating_add(1),
                pivots: self.pivots.saturating_add(pivots),
                warm_nodes: self.warm_nodes.saturating_add(warm),
                warm_pivots: self.warm_pivots.saturating_add(warm * pivots),
                shape: self.shape.node(depth),
                ..self
            }
        }

        pub(crate) fn resolve(self, pivots: u64) -> Counters {
            Counters {
                pivots: self.pivots.saturating_add(pivots),
                ..self
            }
        }

        pub(crate) fn probe(self, pivots: u64) -> Counters {
            Counters {
                probes: self.probes.saturating_add(1),
                probe_pivots: self.probe_pivots.saturating_add(pivots),
                ..self
            }
        }

        pub(crate) fn yielded(self) -> Counters {
            Counters {
                probe_yields: self.probe_yields.saturating_add(1),
                ..self
            }
        }

        pub(crate) fn dive(self, pivots: u64, offered: shared::Offered) -> Counters {
            let improved = match offered {
                shared::Offered::Improved => 1,
                shared::Offered::Kept => 0,
            };

            Counters {
                dives: self.dives.saturating_add(1),
                dive_pivots: self.dive_pivots.saturating_add(pivots),
                dive_incumbents: self.dive_incumbents.saturating_add(improved),
                ..self
            }
        }

        pub(crate) fn pump(self, pivots: u64) -> Counters {
            Counters {
                pumps: self.pumps.saturating_add(1),
                pump_pivots: self.pump_pivots.saturating_add(pivots),
                ..self
            }
        }

        pub(crate) fn refactored(self, count: u64) -> Counters {
            Counters {
                refactors: self.refactors.saturating_add(count),
                ..self
            }
        }

        pub(crate) fn arrived(self, route: record::Route) -> Counters {
            match route {
                record::Route::Jump | record::Route::Plunge => self,
                record::Route::Resume => Counters {
                    resumes: self.resumes.saturating_add(1),
                    ..self
                },
                record::Route::Fallback => Counters {
                    fallbacks: self.fallbacks.saturating_add(1),
                    ..self
                },
            }
        }

        pub(crate) fn fixed(self, count: u64) -> Counters {
            Counters {
                fixings: self.fixings.saturating_add(count),
                ..self
            }
        }

        pub(crate) fn found(self, by: method::Kind) -> Counters {
            Counters {
                incumbents: self.incumbents.found(by),
                ..self
            }
        }

        /// Returns the saturating element-wise sum of `self` and `other`.
        #[expect(
            clippy::should_implement_trait,
            reason = "it saturates, which an `Add` impl would hide"
        )]
        pub fn add(self, other: Counters) -> Counters {
            Counters {
                nodes: self.nodes.saturating_add(other.nodes),
                pivots: self.pivots.saturating_add(other.pivots),
                warm_nodes: self.warm_nodes.saturating_add(other.warm_nodes),
                warm_pivots: self.warm_pivots.saturating_add(other.warm_pivots),
                probes: self.probes.saturating_add(other.probes),
                probe_pivots: self.probe_pivots.saturating_add(other.probe_pivots),
                probe_yields: self.probe_yields.saturating_add(other.probe_yields),
                dives: self.dives.saturating_add(other.dives),
                dive_pivots: self.dive_pivots.saturating_add(other.dive_pivots),
                dive_incumbents: self.dive_incumbents.saturating_add(other.dive_incumbents),
                pumps: self.pumps.saturating_add(other.pumps),
                pump_pivots: self.pump_pivots.saturating_add(other.pump_pivots),
                fixings: self.fixings.saturating_add(other.fixings),
                resumes: self.resumes.saturating_add(other.resumes),
                fallbacks: self.fallbacks.saturating_add(other.fallbacks),
                incumbents: self.incumbents.add(other.incumbents),
                cuts: self.cuts.add(other.cuts),
                openings: self.openings.saturating_add(other.openings),
                root_chunks: self.root_chunks.saturating_add(other.root_chunks),
                root_pivots: self.root_pivots.saturating_add(other.root_pivots),
                resumed_rounds: self.resumed_rounds.saturating_add(other.resumed_rounds),
                refactors: self.refactors.saturating_add(other.refactors),
                shape: self.shape.add(other.shape),
            }
        }
    }
}
pub mod heuristics {
    //! Measurement-only per-route heuristic ledger (`Heuristics`).

    use milp_core::control::work;

    use crate::heur::ledger as heur_ledger;
    use crate::ledger::{self, opening, route};

    /// Per-route heuristic ledger and opening-round summary (for measurement only, excluded from
    /// trace text and equality).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Heuristics {
        routes: [heur_ledger::Ledger; 19],
        opening: opening::Opening,
    }

    impl Heuristics {
        /// Returns the accumulated heuristic ledger for `route`.
        pub fn route(&self, route: route::Route) -> heur_ledger::Ledger {
            self.routes.get(route.index()).copied().unwrap_or_default()
        }

        /// Returns the opening-round and first-root measurement summary.
        pub fn opening(&self) -> opening::Opening {
            self.opening
        }

        pub(crate) fn ran(
            self,
            route: route::Route,
            spent: work::Units,
            found: heur_ledger::Found,
        ) -> Heuristics {
            self.with(route, |ledger| ledger.ran(spent, found))
        }

        pub(crate) fn gated(self, route: route::Route) -> Heuristics {
            self.with(route, heur_ledger::Ledger::gated)
        }

        pub(crate) fn opened(self, bare: Option<ledger::Reason>) -> Heuristics {
            Heuristics {
                opening: self.opening.opened(bare),
                ..self
            }
        }

        pub(crate) fn rooted(self, held: bool, classed: bool) -> Heuristics {
            Heuristics {
                opening: self.opening.rooted(held, classed),
                ..self
            }
        }

        pub(crate) fn add(self, other: Heuristics) -> Heuristics {
            let mut routes = self.routes;
            for (ledger, more) in routes.iter_mut().zip(other.routes) {
                *ledger = ledger.joined(more);
            }

            Heuristics {
                routes,
                opening: self.opening.add(other.opening),
            }
        }

        fn with(
            self,
            route: route::Route,
            change: impl FnOnce(heur_ledger::Ledger) -> heur_ledger::Ledger,
        ) -> Heuristics {
            let mut routes = self.routes;
            if let Some(ledger) = routes.get_mut(route.index()) {
                *ledger = change(*ledger);
            }

            Heuristics { routes, ..self }
        }
    }
}
pub mod incumbents {
    //! Per-method incumbent improvement counts (`Incumbents`).

    use std::fmt;

    use crate::portfolio::method;

    /// Counts of incumbent improvements attributed to each portfolio method or pass.
    #[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
    pub struct Incumbents {
        branch_and_bound: u32,
        construction: u32,
        improvement: u32,
        blocks: u32,
        first_point: u32,
    }

    impl Incumbents {
        /// Returns incumbent improvements found by branch-and-bound.
        pub fn branch_and_bound(&self) -> u32 {
            self.branch_and_bound
        }

        /// Returns incumbent improvements found by post-member construction passes.
        pub fn construction(&self) -> u32 {
            self.construction
        }

        /// Returns incumbent improvements found by post-member improvement and polish passes.
        pub fn improvement(&self) -> u32 {
            self.improvement
        }

        /// Returns incumbent improvements found by the disjoint blocks pre-search pass.
        pub fn blocks(&self) -> u32 {
            self.blocks
        }

        /// Returns incumbent improvements found by first-point construction stages.
        pub fn first_point(&self) -> u32 {
            self.first_point
        }

        pub(crate) fn found(self, by: method::Kind) -> Incumbents {
            match by {
                method::Kind::BranchAndBound => Incumbents {
                    branch_and_bound: self.branch_and_bound.saturating_add(1),
                    ..self
                },
                method::Kind::Construction => Incumbents {
                    construction: self.construction.saturating_add(1),
                    ..self
                },
                method::Kind::Improvement => Incumbents {
                    improvement: self.improvement.saturating_add(1),
                    ..self
                },
                method::Kind::Blocks => Incumbents {
                    blocks: self.blocks.saturating_add(1),
                    ..self
                },
                method::Kind::FirstPoint => Incumbents {
                    first_point: self.first_point.saturating_add(1),
                    ..self
                },
            }
        }

        pub(crate) fn add(self, other: Incumbents) -> Incumbents {
            Incumbents {
                branch_and_bound: self.branch_and_bound.saturating_add(other.branch_and_bound),
                construction: self.construction.saturating_add(other.construction),
                improvement: self.improvement.saturating_add(other.improvement),
                blocks: self.blocks.saturating_add(other.blocks),
                first_point: self.first_point.saturating_add(other.first_point),
            }
        }
    }

    impl fmt::Debug for Incumbents {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            let mut out = f.debug_struct("Incumbents");
            out.field("branch_and_bound", &self.branch_and_bound)
                .field("construction", &self.construction)
                .field("improvement", &self.improvement)
                .field("blocks", &self.blocks);
            if self.first_point != 0 {
                out.field("first_point", &self.first_point);
            }

            out.finish()
        }
    }
}
pub mod kept {
    //! Combined component domain pairing a caller [`ledger::Hook`] with a [`ledger::Ledger`] and
    //! optional per-level VIPR proof collector.

    use milp_core::certificate::{self, proof};
    use milp_core::control::{memory, tally};
    use milp_core::model::{level, value};
    use milp_core::space::{change, record, shared};

    use crate::certificate::manifest::levelled;
    use crate::heur::ledger as heur_ledger;
    use crate::ledger::{self, counters as ledger_counters, route};
    use crate::member::search;
    use crate::portfolio::method;
    use crate::state;

    /// Component domain combining caller ranking hooks (`D`), deterministic [`ledger::Ledger`], and
    /// optional [`levelled::Levelled`] VIPR proof collection.
    #[derive(Clone, Debug)]
    pub struct Kept<D> {
        ledger: ledger::Ledger,
        hook: D,
        collected: Option<levelled::Levelled>,
        running: Option<method::Kind>,
    }

    impl<D: ledger::Hook> Kept<D> {
        /// Creates a domain wrapping `hook` with an empty ledger at `level` and proof recording off.
        pub fn new(hook: D, level: level::Id) -> Kept<D> {
            Kept {
                ledger: ledger::Ledger::new(level),
                hook,
                collected: None,
                running: None,
            }
        }

        /// Enables per-level VIPR proof collection from the running level onward, capped at `cap`
        /// bytes per level.
        pub fn collect(&mut self, cap: memory::Bytes) {
            self.collected = Some(levelled::Levelled::new(self.ledger.level(), cap));
        }

        /// Returns the collected per-level proof segments, or `None` if proof recording was not
        /// enabled.
        pub fn collected(&self) -> Option<&levelled::Levelled> {
            self.collected.as_ref()
        }

        /// Records the inherited incumbent value at `level` for proof cutoff tracking when proof
        /// recording is active.
        pub fn inherited(&mut self, level: level::Id, value: value::Value) {
            if let Some(collected) = self.collected.as_mut() {
                collected.inherited(level, value);
            }
        }

        /// Records the leaving incumbent primal point for the running level when proof recording is
        /// active.
        pub fn leave(&mut self, point: Option<Vec<i64>>) {
            if let Some(collected) = self.collected.as_mut() {
                collected.leave(point);
            }
        }

        /// Returns an immutable reference to the caller hook.
        pub fn hook(&self) -> &D {
            &self.hook
        }

        /// Returns an immutable reference to the component ledger.
        pub fn ledger(&self) -> &ledger::Ledger {
            &self.ledger
        }

        /// Returns a mutable reference to the component ledger.
        pub fn ledger_mut(&mut self) -> &mut ledger::Ledger {
            &mut self.ledger
        }
    }

    impl<D: ledger::Hook> state::Domain for Kept<D> {
        type Witness = D::Witness;
        type Rank = D::Rank;
        type Method = method::Kind;

        fn rank(&self, witness: &D::Witness, level: level::Id) -> Option<D::Rank> {
            self.hook.rank(witness, level)
        }

        fn value(&self, rank: &D::Rank) -> value::Value {
            self.hook.value(rank)
        }

        fn counters(&self) -> &record::Counters {
            self.ledger.read_back()
        }

        fn switched(&mut self, level: level::View) {
            self.ledger.switched(level.id());
            if let Some(collected) = self.collected.as_mut() {
                collected.begin(level.id());
            }
            self.hook.switched(level);
        }

        fn found(&mut self, by: method::Kind, level: level::Id, value: value::Value) {
            self.ledger.found(by);
            if let Some(collected) = self.collected.as_mut() {
                collected.found(level, value);
            }
            self.hook.found(by, level, value);
        }

        fn proved(&mut self, level: level::Id, bound: proof::Proven) {
            if let Some(collected) = self.collected.as_mut() {
                collected.proved(level, bound);
            }
            self.hook.proved(level, bound);
        }

        fn fixed(&mut self, level: level::Id, change: change::Change) {
            self.ledger.fixing();
            self.hook.fixed(level, change);
        }

        fn advancing(&mut self, by: method::Kind) {
            self.running = Some(by);
        }
    }

    impl<D: ledger::Hook> record::Recorder for Kept<D> {
        fn count(&mut self, tally: tally::Tally) {
            record::Recorder::count(&mut self.ledger, tally);
        }

        fn time(&mut self, span: record::Span) {
            record::Recorder::time(&mut self.ledger, span);
        }

        fn event(&mut self, event: record::Event) {
            if let record::Event::Lazy {
                source,
                family,
                rows,
            } = event
            {
                self.hook.rejected(source, family, rows);
            }
            let solved = matches!(event, record::Event::Solved);
            record::Recorder::event(&mut self.ledger, event);
            if solved {
                self.hook.solved_root(self.ledger.level());
            }
        }

        fn sink(&mut self) -> Option<&mut dyn certificate::Sink> {
            match self.running {
                Some(method::Kind::BranchAndBound) => self
                    .collected
                    .as_mut()
                    .map(|collected| collected as &mut dyn certificate::Sink),
                Some(_) | None => None,
            }
        }
    }

    // A level's root is solved once the ledger holds its root bound, as it does from the first solve.
    impl<D> ledger::Rooted for Kept<D> {
        fn rooted(&self, level: level::Id) -> bool {
            self.ledger.roots().iter().any(|root| root.level() == level)
        }
    }

    // The nodes the search reports it has left to settle, which only the caller's report reads.
    impl<D> search::Outstanding for Kept<D> {
        fn outstanding(&mut self, open: Option<u64>) {
            self.ledger.outstanding(open);
        }
    }

    // What the methods record, counted in the trace.
    impl record::Recorder for ledger::Ledger {
        fn count(&mut self, tally: tally::Tally) {
            ledger::Ledger::count(self, tally);
        }

        fn time(&mut self, span: record::Span) {
            ledger::Ledger::time(
                self,
                match span {
                    record::Span::Setup(took) => ledger::Timing::setup_took(took),
                    record::Span::Action(took) => ledger::Timing::action_took(took),
                },
            );
        }

        fn event(&mut self, event: record::Event) {
            match event {
                record::Event::Opened => self.counted(ledger_counters::Counters::open),
                record::Event::Chunked { pivots } => self.counted(|counted| counted.chunk(pivots)),
                record::Event::Rooted {
                    before,
                    offset,
                    effort,
                    held,
                    classed,
                } => self.root(before, offset, effort, (held, classed)),
                record::Event::Reached { after } => self.reach(after),
                record::Event::Cut(cuts) => self.cut(cuts),
                record::Event::Resumed => self.counted(ledger_counters::Counters::resumed),
                record::Event::Node {
                    pivots,
                    warmth,
                    depth,
                } => self.node(pivots, warmth, depth),
                record::Event::Resolved { pivots } => {
                    self.counted(|counted| counted.resolve(pivots))
                }
                record::Event::Refactored { count } => {
                    self.counted(|counted| counted.refactored(count))
                }
                record::Event::Arrived(route) => self.counted(|counted| counted.arrived(route)),
                record::Event::Dived {
                    pivots,
                    work,
                    offered,
                    contained,
                } => {
                    // A dive that reached no integral point made none; one set aside on an engine
                    // fault is counted apart.
                    let found = match (contained, offered) {
                        (true, _) => heur_ledger::Found::Faulted,
                        (false, Some(shared::Offered::Improved)) => heur_ledger::Found::Yes,
                        (false, Some(shared::Offered::Kept)) => heur_ledger::Found::Refused,
                        (false, None) => heur_ledger::Found::Empty,
                    };
                    self.heuristic(|kept| kept.ran(route::Route::Dive, work, found));
                    self.counted(|counted| {
                        counted.dive(pivots, offered.unwrap_or(shared::Offered::Kept))
                    })
                }
                record::Event::Pumped {
                    pivots,
                    work,
                    offered,
                } => {
                    let found = match offered {
                        Some(shared::Offered::Improved) => heur_ledger::Found::Yes,
                        Some(shared::Offered::Kept) => heur_ledger::Found::Refused,
                        None => heur_ledger::Found::Empty,
                    };
                    self.heuristic(|kept| kept.ran(route::Route::Pump, work, found));
                    self.counted(|counted| counted.pump(pivots))
                }
                record::Event::Constructed {
                    by,
                    offered,
                    points,
                    work,
                } => {
                    let found = match (offered, points) {
                        (Some(shared::Offered::Improved), _) => heur_ledger::Found::Yes,
                        (_, 0) => heur_ledger::Found::Empty,
                        (Some(shared::Offered::Kept) | None, _) => heur_ledger::Found::Refused,
                    };
                    self.heuristic(|kept| kept.ran(route::Route::constructed(by), work, found));
                }
                record::Event::Gated(by) => {
                    self.heuristic(|kept| kept.gated(route::Route::constructed(by)))
                }
                record::Event::Probed { pivots } => self.counted(|counted| counted.probe(pivots)),
                record::Event::Yielded => self.counted(ledger_counters::Counters::yielded),
                record::Event::Pruned(prune) => self.counted(|counted| counted.pruned(prune)),
                record::Event::StrongFixed { count, depth } => {
                    self.counted(|counted| counted.strong_fixed(count, depth))
                }
                record::Event::ProbeWork { units, depth } => {
                    self.counted(|counted| counted.probed(units, depth))
                }
                record::Event::Fixed { count } => self.fixed(count),
                // A first root solve counts nothing here; the domain hands it to the hook.
                record::Event::Solved => {}
                record::Event::Repaired { how, work } => {
                    let found = match how {
                        record::Repaired::Improved => heur_ledger::Found::Yes,
                        record::Repaired::Kept | record::Repaired::Refused => {
                            heur_ledger::Found::Refused
                        }
                        record::Repaired::Unmet | record::Repaired::Broken => {
                            heur_ledger::Found::Empty
                        }
                    };
                    self.heuristic(|kept| kept.ran(route::Route::Repair, work, found));
                }
                // A family's rejection is the trace's to read; the ledger counts nothing of it.
                record::Event::Lazy { .. } => {}
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::model::{level, value};
        use milp_core::space::{lazy, record};

        use crate::ledger::{self, kept};
        use crate::lex::levels;

        // A hook that keeps the lazy families' rejections it hears.
        #[derive(Clone, Debug, Default)]
        struct Heard {
            rejected: Vec<(lazy::Source, lazy::Id, u64)>,
        }

        impl ledger::Hook for Heard {
            type Witness = ();
            type Rank = i128;

            fn rank(&self, _witness: &(), _level: level::Id) -> Option<i128> {
                Some(0)
            }

            fn value(&self, rank: &i128) -> value::Value {
                value::Value::from(*rank)
            }

            fn participation(&self, _witness: &()) -> levels::Participation {
                levels::Participation::Taking
            }

            fn rejected(&mut self, source: lazy::Source, family: lazy::Id, rows: u64) {
                self.rejected.push((source, family, rows));
            }
        }

        // The hook hears each rejection the search records, with its source, family and rows, before
        // the ledger records it, and of no other event.
        #[test]
        fn the_hook_hears_each_lazy_rejection_and_nothing_else() {
            let mut kept = kept::Kept::new(Heard::default(), level::Id::new(0));
            record::Recorder::event(&mut kept, record::Event::Solved);
            record::Recorder::event(
                &mut kept,
                record::Event::Lazy {
                    source: lazy::Source::Node,
                    family: lazy::Id::new(3),
                    rows: 2,
                },
            );
            record::Recorder::event(
                &mut kept,
                record::Event::Lazy {
                    source: lazy::Source::Heuristic,
                    family: lazy::Id::new(1),
                    rows: 1,
                },
            );

            assert_eq!(
                kept.hook().rejected,
                vec![
                    (lazy::Source::Node, lazy::Id::new(3), 2),
                    (lazy::Source::Heuristic, lazy::Id::new(1), 1),
                ]
            );
        }
    }
}
pub mod opening {
    //! Opening-round and first-root measurement counters (`Opening`).

    use crate::ledger;

    /// Measurement counts of opening-round outcomes and first root LP optima across levels and pieces.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Opening {
        reached: u64,
        bare: [u64; 5],
        roots: u64,
        rooted_bare: u64,
        unclassed: u64,
    }

    impl Opening {
        /// Returns the number of runs that reached the end of their opening round without proving
        /// infeasibility.
        pub fn reached(&self) -> u64 {
            self.reached
        }

        /// Returns how many opening rounds ended without an incumbent for `reason`.
        pub fn bare(&self, reason: ledger::Reason) -> u64 {
            self.bare.get(reason.index()).copied().unwrap_or(0)
        }

        /// Returns total first root LP optima observed.
        pub fn roots(&self) -> u64 {
            self.roots
        }

        /// Returns how many first root LP optima were reached with no incumbent held.
        pub fn rooted_bare(&self) -> u64 {
            self.rooted_bare
        }

        /// Returns how many first root LP optima had unclassed branching priorities.
        pub fn unclassed(&self) -> u64 {
            self.unclassed
        }

        // One more run at the end of its opening round, with no incumbent for `bare` when given.
        pub(crate) fn opened(self, bare: Option<ledger::Reason>) -> Opening {
            let mut counts = self.bare;
            if let Some(count) = bare.and_then(|reason| counts.get_mut(reason.index())) {
                *count = count.saturating_add(1);
            }

            Opening {
                reached: self
                    .reached
                    .saturating_add(u64::from(bare != Some(ledger::Reason::Infeasible))),
                bare: counts,
                ..self
            }
        }

        // One more first root optimum, with or without an incumbent, over a formulation that ranks a
        // class or none.
        pub(crate) fn rooted(self, held: bool, classed: bool) -> Opening {
            Opening {
                roots: self.roots.saturating_add(1),
                rooted_bare: self.rooted_bare.saturating_add(u64::from(!held)),
                unclassed: self.unclassed.saturating_add(u64::from(!classed)),
                ..self
            }
        }

        pub(crate) fn add(self, other: Opening) -> Opening {
            let mut bare = self.bare;
            for (count, more) in bare.iter_mut().zip(other.bare) {
                *count = count.saturating_add(more);
            }

            Opening {
                reached: self.reached.saturating_add(other.reached),
                bare,
                roots: self.roots.saturating_add(other.roots),
                rooted_bare: self.rooted_bare.saturating_add(other.rooted_bare),
                unclassed: self.unclassed.saturating_add(other.unclassed),
            }
        }
    }
}
pub mod prunes {
    //! Per-site node-closing counts and depth sums (`Prunes`).

    use milp_core::space::record;

    /// Counts and summed depths of node, strong-branch child, and dive closings per [`record::Site`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Prunes {
        counts: [u64; 14],
        depths: [u64; 14],
    }

    impl Prunes {
        /// Returns the number of closings recorded at `site`.
        pub fn count(&self, site: record::Site) -> u64 {
            Prunes::slot(site)
                .and_then(|slot| self.counts.get(slot))
                .copied()
                .unwrap_or(0)
        }

        /// Returns the sum of tree depths across all closings recorded at `site`.
        pub fn depths(&self, site: record::Site) -> u64 {
            Prunes::slot(site)
                .and_then(|slot| self.depths.get(slot))
                .copied()
                .unwrap_or(0)
        }

        pub(crate) fn pruned(self, prune: record::Prune) -> Prunes {
            let mut counts = self.counts;
            let mut depths = self.depths;
            if let Some(slot) = Prunes::slot(prune.site) {
                if let Some(count) = counts.get_mut(slot) {
                    *count = count.saturating_add(1);
                }
                if let Some(depth) = depths.get_mut(slot) {
                    *depth = depth.saturating_add(u64::from(prune.depth));
                }
            }

            Prunes { counts, depths }
        }

        /// Returns the saturating element-wise sum of `self` and `other`.
        #[expect(
            clippy::should_implement_trait,
            reason = "it saturates, which an `Add` impl would hide"
        )]
        pub fn add(self, other: Prunes) -> Prunes {
            let mut counts = self.counts;
            let mut depths = self.depths;
            for (count, theirs) in counts.iter_mut().zip(other.counts) {
                *count = count.saturating_add(theirs);
            }
            for (depth, theirs) in depths.iter_mut().zip(other.depths) {
                *depth = depth.saturating_add(theirs);
            }

            Prunes { counts, depths }
        }

        fn slot(site: record::Site) -> Option<usize> {
            record::Site::ALL.iter().position(|listed| *listed == site)
        }
    }
}
pub mod route {
    //! Primal heuristic route enumeration (`Route`).

    use milp_core::space::record;

    /// Distinct primal construction, repair, dive, and first-point routes tracked by
    /// [`super::heuristics::Heuristics`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Route {
        /// Rival construction seed pass.
        Seed,
        /// Steered or unsteered post-member construction pass.
        Steered,
        /// Lagrangian primal repair.
        Repair,
        /// Branch-and-bound rounding dive.
        Dive,
        /// First-point zero-point probe.
        Zero,
        /// First-point lower-bound probe.
        Lower,
        /// First-point upper-bound probe.
        Upper,
        /// First-point cost-direction probe.
        Cost,
        /// First-point lock-direction probe.
        Lock,
        /// First-point sweep stage.
        Sweep,
        /// First-point lock-guided fixing stage.
        Fix,
        /// First-point post-fixing construction stage.
        Construct,
        /// First-point child branch-and-bound stage.
        Child,
        /// First-point lock-ordered propagation dive.
        Locks,
        /// First-point objective-ordered propagation dive.
        Objective,
        /// First-point constrained propagation dive.
        Constrained,
        /// First-point raised-bound propagation dive.
        Raised,
        /// First-point jump stage.
        Jump,
        /// Root feasibility pump.
        Pump,
    }

    impl Route {
        /// All 19 heuristic routes in canonical reporting order.
        pub const ALL: [Route; 19] = [
            Route::Seed,
            Route::Steered,
            Route::Repair,
            Route::Dive,
            Route::Zero,
            Route::Lower,
            Route::Upper,
            Route::Cost,
            Route::Lock,
            Route::Sweep,
            Route::Fix,
            Route::Construct,
            Route::Child,
            Route::Locks,
            Route::Objective,
            Route::Constrained,
            Route::Raised,
            Route::Jump,
            Route::Pump,
        ];

        /// Returns the stable display identifier for this route.
        pub fn name(self) -> &'static str {
            match self {
                Route::Seed => "seed",
                Route::Steered => "steered",
                Route::Repair => "repair",
                Route::Dive => "dive",
                Route::Zero => "first-point/zero",
                Route::Lower => "first-point/lower",
                Route::Upper => "first-point/upper",
                Route::Cost => "first-point/cost",
                Route::Lock => "first-point/lock",
                Route::Sweep => "first-point/sweep",
                Route::Fix => "first-point/fix",
                Route::Construct => "first-point/construct",
                Route::Child => "first-point/child",
                Route::Locks => "first-point/dive-locks",
                Route::Objective => "first-point/dive-objective",
                Route::Constrained => "first-point/dive-constrained",
                Route::Raised => "first-point/dive-raised",
                Route::Jump => "first-point/jump",
                Route::Pump => "first-point/pump",
            }
        }

        pub(crate) fn index(self) -> usize {
            match self {
                Route::Seed => 0,
                Route::Steered => 1,
                Route::Repair => 2,
                Route::Dive => 3,
                Route::Zero => 4,
                Route::Lower => 5,
                Route::Upper => 6,
                Route::Cost => 7,
                Route::Lock => 8,
                Route::Sweep => 9,
                Route::Fix => 10,
                Route::Construct => 11,
                Route::Child => 12,
                Route::Locks => 13,
                Route::Objective => 14,
                Route::Constrained => 15,
                Route::Raised => 16,
                Route::Jump => 17,
                Route::Pump => 18,
            }
        }

        // The first-point stage a heuristic of the setup's manager stands for, by its id there: the
        // five box points in order, the sweep, the lock-guided fixing, the construction after it, then
        // the four dives, then the jump. The child runs inside the fixing's call and has no id; the
        // pump runs in the search, after the manager.
        pub(crate) fn first(id: crate::heur::Id) -> Route {
            match id.get() {
                0 => Route::Zero,
                1 => Route::Lower,
                2 => Route::Upper,
                3 => Route::Cost,
                4 => Route::Lock,
                5 => Route::Sweep,
                6 => Route::Fix,
                7 => Route::Construct,
                8 => Route::Locks,
                9 => Route::Objective,
                10 => Route::Constrained,
                12 => Route::Jump,
                _ => Route::Raised,
            }
        }

        // Whether the stage's points are written in the level's original problem, so they are crushed
        // into the members' problem before they are offered; the other stages read the members'
        // problem itself.
        pub(crate) fn original(self) -> bool {
            matches!(
                self,
                Route::Zero
                    | Route::Lower
                    | Route::Upper
                    | Route::Cost
                    | Route::Lock
                    | Route::Sweep
            )
        }

        // The route of a construction's pass.
        pub(crate) fn constructed(by: record::Constructed) -> Route {
            match by {
                record::Constructed::Seed => Route::Seed,
                record::Constructed::Steered => Route::Steered,
            }
        }
    }
}
pub mod shape {
    //! Branch-and-bound tree shape measurement histograms (`Shape`).

    use milp_core::space::record;

    use crate::ledger::{self, prunes};

    /// Tree-shape histograms recording node depth bands, deepest node, prune sites, strong-branch
    /// fixings, and probing work by depth band.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Shape {
        nodes: ledger::Depths,
        deepest: u32,
        prunes: prunes::Prunes,
        strong_fixings: ledger::Depths,
        strong_fixed_nodes: u64,
        probe_work: ledger::Depths,
    }

    impl Shape {
        /// Returns node counts grouped by tree depth band.
        pub fn nodes(&self) -> ledger::Depths {
            self.nodes
        }

        /// Returns the deepest tree depth reached.
        pub fn deepest(&self) -> u32 {
            self.deepest
        }

        /// Returns node, child, and dive closing counts and depth sums by site.
        pub fn prunes(&self) -> prunes::Prunes {
            self.prunes
        }

        /// Returns bounds fixed by strong branching grouped by node depth band.
        pub fn strong_fixings(&self) -> ledger::Depths {
            self.strong_fixings
        }

        /// Returns the number of nodes at which strong branching fixed at least one bound.
        pub fn strong_fixed_nodes(&self) -> u64 {
            self.strong_fixed_nodes
        }

        /// Returns strong-branching probe work grouped by node depth band.
        pub fn probe_work(&self) -> ledger::Depths {
            self.probe_work
        }

        /// Returns the combined tree shape (saturating sums and maximum `deepest`).
        #[expect(
            clippy::should_implement_trait,
            reason = "it saturates, which an `Add` impl would hide"
        )]
        pub fn add(self, other: Shape) -> Shape {
            Shape {
                nodes: self.nodes.add(other.nodes),
                deepest: self.deepest.max(other.deepest),
                prunes: self.prunes.add(other.prunes),
                strong_fixings: self.strong_fixings.add(other.strong_fixings),
                strong_fixed_nodes: self
                    .strong_fixed_nodes
                    .saturating_add(other.strong_fixed_nodes),
                probe_work: self.probe_work.add(other.probe_work),
            }
        }

        pub(crate) fn node(self, depth: u32) -> Shape {
            Shape {
                nodes: self.nodes.at(depth, 1),
                deepest: self.deepest.max(depth),
                ..self
            }
        }

        pub(crate) fn pruned(self, prune: record::Prune) -> Shape {
            Shape {
                prunes: self.prunes.pruned(prune),
                ..self
            }
        }

        pub(crate) fn strong_fixed(self, count: u64, depth: u32) -> Shape {
            Shape {
                strong_fixings: self.strong_fixings.at(depth, count),
                strong_fixed_nodes: self.strong_fixed_nodes.saturating_add(u64::from(count > 0)),
                ..self
            }
        }

        pub(crate) fn probed(self, units: u64, depth: u32) -> Shape {
            Shape {
                probe_work: self.probe_work.at(depth, units),
                ..self
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::model::level;
        use milp_core::space::record;

        use crate::ledger;

        fn closed(site: record::Site, depth: u32) -> record::Event {
            record::Event::Pruned(record::Prune { site, depth })
        }

        // The ledger counts each closing by its site with its depth, the nodes by depth band and the
        // deepest, strong fixings and probe work by band, and none of it moves the counters the budget
        // is audited by.
        #[test]
        fn the_shape_counts_closings_by_site_and_depth() {
            let mut ledger = ledger::Ledger::new(level::Id::new(0));
            let events = [
                record::Event::Node {
                    pivots: 3,
                    warmth: record::Warmth::Root,
                    depth: 0,
                },
                record::Event::Node {
                    pivots: 2,
                    warmth: record::Warmth::Warm,
                    depth: 5,
                },
                closed(record::Site::NodeCutoff, 5),
                closed(record::Site::NodeCutoff, 2),
                closed(record::Site::Tie, 40),
                record::Event::StrongFixed { count: 2, depth: 1 },
                record::Event::StrongFixed { count: 0, depth: 1 },
                record::Event::ProbeWork {
                    units: 70,
                    depth: 9,
                },
            ];
            for event in events {
                record::Recorder::event(&mut ledger, event);
            }
            let counters = ledger.counters();
            let shape = counters.shape();

            assert_eq!(counters.nodes(), 2);
            assert_eq!(counters.pivots(), 5);
            assert_eq!(shape.prunes().count(record::Site::NodeCutoff), 2);
            assert_eq!(shape.prunes().depths(record::Site::NodeCutoff), 7);
            assert_eq!(shape.prunes().count(record::Site::Tie), 1);
            assert_eq!(shape.prunes().count(record::Site::NodeInfeasible), 0);
            assert_eq!(shape.nodes().band(0), 1);
            assert_eq!(shape.nodes().band(3), 1);
            assert_eq!(shape.nodes().total(), 2);
            assert_eq!(shape.deepest(), 5);
            assert_eq!(shape.strong_fixings().band(1), 2);
            assert_eq!(shape.strong_fixed_nodes(), 1);
            assert_eq!(shape.probe_work().band(4), 70);
            assert_eq!(
                counters
                    .add(counters)
                    .shape()
                    .prunes()
                    .count(record::Site::Tie),
                2
            );
            assert_eq!(counters.add(counters).shape().deepest(), 5);
        }

        // Every site has its own slot, in the order the list gives, and a depth of 32 or more lands in
        // the last band.
        #[test]
        fn every_site_and_band_is_kept_apart() {
            let mut ledger = ledger::Ledger::new(level::Id::new(0));
            for (times, site) in (1_u32..).zip(record::Site::ALL) {
                for _ in 0..times {
                    record::Recorder::event(&mut ledger, closed(site, 100));
                }
            }
            record::Recorder::event(
                &mut ledger,
                record::Event::Node {
                    pivots: 0,
                    warmth: record::Warmth::Warm,
                    depth: 100,
                },
            );
            let shape = ledger.counters().shape();

            for (times, site) in (1_u64..).zip(record::Site::ALL) {
                assert_eq!(shape.prunes().count(site), times, "{site:?}");
                assert_eq!(shape.prunes().depths(site), 100 * times, "{site:?}");
            }
            assert_eq!(shape.nodes().band(6), 1);
        }
    }
}
pub mod trace {
    //! Caller-labeled deterministic solve traces (`Trace<L>`), root bound summaries (`Root<L>`),
    //! and setup accounting (`Setup`, `Reductions`).

    use std::fmt;
    use std::hash::{Hash, Hasher};

    use milp_core::control::{tally, work};
    use milp_core::model::level;
    use milp_core::space::{self, acceptor, hold};

    use crate::ledger::{self, counters, heuristics};
    use crate::lex::component;
    use crate::portfolio::method;
    use crate::state;

    /// Deterministic trace aggregated across all solved components under caller level labels `L`.
    ///
    /// Equality, hashing, and [`Trace::text`] exclude wall-clock [`Timing`](ledger::Timing) and
    /// measurement-only heuristic histograms so identical runs produce identical traces.
    #[derive(Clone, Debug)]
    pub struct Trace<L: Label> {
        found_by: Option<method::Kind>,
        proved_by: Option<ledger::Proof>,
        work: work::Units,
        counters: counters::Counters,
        ties: Option<state::Ties>,
        allowance: Option<work::Units>,
        searches: Vec<Option<ledger::Tie>>,
        gaps: Vec<(work::Units, L, i64)>,
        reductions: Reductions,
        roots: Vec<Root<L>>,
        tally: tally::Tally,
        timing: ledger::Timing,
        heuristics: heuristics::Heuristics,
    }

    impl<L: Label> Trace<L> {
        /// Creates an empty trace for a solve decided before any search ran.
        pub fn settled(proved_by: Option<ledger::Proof>, ties: Option<state::Ties>) -> Trace<L> {
            Trace {
                found_by: None,
                proved_by,
                work: work::Units::new(0),
                counters: counters::Counters::default(),
                ties,
                allowance: None,
                searches: Vec::new(),
                gaps: Vec::new(),
                reductions: Reductions::default(),
                roots: Vec::new(),
                tally: tally::Tally::default(),
                timing: ledger::Timing::default(),
                heuristics: heuristics::Heuristics::default(),
            }
        }

        /// Aggregates a deterministic trace from solved `components`, caller `setup`, last-level
        /// `ties`, optional open-level `gap`, and level-naming closure `label`.
        pub fn of<'p, A, D>(
            components: &[component::Component<'p, A, D>],
            setup: Setup,
            ties: Option<state::Ties>,
            gap: Option<(L, i64)>,
            label: impl Fn(&D, level::Id) -> Option<L>,
        ) -> Trace<L>
        where
            A: acceptor::Acceptor + hold::HoldLowering + space::Space,
            D: ledger::Hook<Witness = A::Witness>,
        {
            let states: Vec<_> = components
                .iter()
                .flat_map(component::Component::states)
                .collect();
            let work = work::Units::new(
                states
                    .iter()
                    .map(|state| state.spent().get())
                    .fold(setup.work().get(), u64::saturating_add),
            );
            let proved_by = match states.is_empty() {
                true => Some(ledger::Proof::Reduction),
                false => states
                    .iter()
                    .find_map(|state| state.proved_by())
                    .map(ledger::Proof::Method),
            };

            Trace {
                found_by: components.iter().find_map(component::Component::found_by),
                proved_by,
                work,
                counters: states
                    .iter()
                    .fold(counters::Counters::default(), |total, state| {
                        total.add(state.domain().ledger().counters())
                    }),
                ties,
                allowance: states
                    .iter()
                    .find_map(|state| state.tie_search().allowance()),
                searches: states
                    .iter()
                    .map(|state| ledger::Tie::of(state.tie_search(), state.spent()))
                    .collect(),
                gaps: gap
                    .into_iter()
                    .map(|(label, gap)| (work, label, gap))
                    .collect(),
                reductions: setup.reductions(),
                roots: states
                    .iter()
                    .flat_map(|state| {
                        let hook = state.domain().hook();
                        state
                            .domain()
                            .ledger()
                            .roots()
                            .iter()
                            .filter_map(|root| Some(Root::new(label(hook, root.level())?, root)))
                            .collect::<Vec<_>>()
                    })
                    .collect(),
                tally: states.iter().fold(setup.tally(), |total, state| {
                    total.add(state.domain().ledger().tally())
                }),
                timing: states.iter().fold(setup.timing(), |timing, state| {
                    timing.add(state.domain().ledger().timing())
                }),
                heuristics: states
                    .iter()
                    .fold(heuristics::Heuristics::default(), |total, state| {
                        total.add(state.domain().ledger().heuristics())
                    }),
            }
        }

        /// Returns the method that found the first component incumbent, if any.
        pub fn found_by(&self) -> Option<method::Kind> {
            self.found_by
        }

        /// Returns what proved the solve's terminal claim, if any.
        pub fn proved_by(&self) -> Option<ledger::Proof> {
            self.proved_by
        }

        /// Returns total deterministic work spent across setup and all components.
        pub fn work(&self) -> work::Units {
            self.work
        }

        /// Returns summed deterministic solver counters.
        pub fn counters(&self) -> counters::Counters {
            self.counters
        }

        /// Returns summed measurement-only heuristic histograms.
        pub fn heuristics(&self) -> heuristics::Heuristics {
            self.heuristics
        }

        /// Returns total cutting planes appended across all families.
        pub fn cuts(&self) -> u64 {
            self.counters.cuts().total()
        }

        /// Returns the last-level tie-break status, if applicable.
        pub fn ties(&self) -> Option<state::Ties> {
            self.ties
        }

        /// Returns the configured last-level tie-search allowance, or `None` when unbounded.
        pub fn allowance(&self) -> Option<work::Units> {
            self.allowance
        }

        /// Returns per-case last-level tie-search summaries in component order.
        pub fn searches(&self) -> &[Option<ledger::Tie>] {
            &self.searches
        }

        /// Returns recorded `(work, label, gap)` entries for the first open level.
        pub fn gaps(&self) -> &[(work::Units, L, i64)] {
            &self.gaps
        }

        /// Returns pre-search column-stage reduction counts.
        pub fn reductions(&self) -> Reductions {
            self.reductions
        }

        /// Returns caller-labeled root LP bound summaries across all components.
        pub fn roots(&self) -> &[Root<L>] {
            &self.roots
        }

        /// Returns raw work tally counts summed across setup and all components.
        pub fn tally(&self) -> tally::Tally {
            self.tally
        }

        /// Returns aggregated wall-clock overrun timing spans.
        pub fn timing(&self) -> ledger::Timing {
            self.timing
        }

        /// Renders the deterministic trace text used for replay comparison and snapshots.
        pub fn text(&self) -> String {
            let Trace {
                found_by,
                proved_by,
                work,
                counters,
                ties,
                allowance,
                searches,
                gaps,
                reductions,
                roots,
                tally,
                timing: _,
                heuristics: _,
            } = self;

            let tally = tally::Recorded::of(tally);
            let search = match allowance {
                Some(allowance) => format!("allowance: {allowance:?}, searches: {searches:?}, "),
                None => String::new(),
            };

            format!(
                "Trace {{ found_by: {found_by:?}, proved_by: {proved_by:?}, work: {work:?}, \
                 counters: {counters:?}, ties: {ties:?}, {search}gaps: {gaps:?}, \
                 reductions: {reductions:?}, roots: {roots:?}, tally: {tally:?} }}"
            )
        }
    }

    // Every field but the timing, and the searches only when an allowance was set, as the text has
    // them; destructured so a field added later must be placed here too.
    impl<L: Label> PartialEq for Trace<L> {
        fn eq(&self, other: &Trace<L>) -> bool {
            let Trace {
                found_by,
                proved_by,
                work,
                counters,
                ties,
                allowance,
                searches,
                gaps,
                reductions,
                roots,
                tally,
                timing: _,
                heuristics: _,
            } = self;

            *found_by == other.found_by
                && *proved_by == other.proved_by
                && *work == other.work
                && *counters == other.counters
                && *ties == other.ties
                && *allowance == other.allowance
                && (allowance.is_none() || *searches == other.searches)
                && *gaps == other.gaps
                && *reductions == other.reductions
                && *roots == other.roots
                && *tally == other.tally
        }
    }

    impl<L: Label> Eq for Trace<L> {}

    impl<L: Label> Hash for Trace<L> {
        fn hash<H: Hasher>(&self, state: &mut H) {
            let Trace {
                found_by,
                proved_by,
                work,
                counters,
                ties,
                allowance,
                searches,
                gaps,
                reductions,
                roots,
                tally,
                timing: _,
                heuristics: _,
            } = self;

            found_by.hash(state);
            proved_by.hash(state);
            work.hash(state);
            counters.hash(state);
            ties.hash(state);
            if allowance.is_some() {
                allowance.hash(state);
                searches.hash(state);
            }
            gaps.hash(state);
            reductions.hash(state);
            roots.hash(state);
            tally.hash(state);
        }
    }

    /// Caller-defined level label formatted, compared, and hashed inside [`Trace`] and [`Root`].
    pub trait Label: Copy + Eq + Hash + fmt::Debug {
        /// Field name used when debug-formatting [`Root`].
        const FIELD: &'static str;
    }

    /// Pre-search reduction counts aggregated across all components of a solve.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
    pub struct Reductions {
        merged: u32,
        dominated: u32,
        components: u32,
    }

    impl Reductions {
        /// Creates a reduction summary from `merged`, `dominated`, and `components` counts.
        pub fn new(merged: u32, dominated: u32, components: u32) -> Reductions {
            Reductions {
                merged,
                dominated,
                components,
            }
        }

        /// Returns the number of columns merged by the column stage.
        pub fn merged(&self) -> u32 {
            self.merged
        }

        /// Returns the number of columns eliminated by dominance.
        pub fn dominated(&self) -> u32 {
            self.dominated
        }

        /// Returns the number of independent components solved.
        pub fn components(&self) -> u32 {
            self.components
        }
    }

    /// Caller-labeled root LP bound summary before and after the root cutting-plane loop.
    #[derive(Clone, Copy)]
    pub struct Root<L> {
        label: L,
        root: ledger::Root,
    }

    impl<L: Label> Root<L> {
        /// Returns the caller level label.
        pub fn label(&self) -> L {
            self.label
        }

        /// Returns the approximate root bound before cuts including the level offset.
        pub fn before(&self) -> f64 {
            self.root.before().approximate() + self.root.offset() as f64
        }

        /// Returns the approximate root bound after cuts including the level offset.
        pub fn after(&self) -> f64 {
            self.root.after().approximate() + self.root.offset() as f64
        }

        /// Returns the LP pivots spent solving the root LP.
        pub fn pivots(&self) -> u64 {
            self.root.effort().pivots()
        }

        /// Returns the number of LP chunks spent solving the root LP.
        pub fn chunks(&self) -> u64 {
            self.root.effort().chunks()
        }

        /// Returns the underlying exact [`ledger::Root`] record.
        pub fn root(&self) -> &ledger::Root {
            &self.root
        }

        pub(crate) fn new(label: L, root: &ledger::Root) -> Root<L> {
            Root { label, root: *root }
        }
    }

    impl<L: Label> fmt::Debug for Root<L> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("Root")
                .field(L::FIELD, &self.label)
                .field("before", &self.root.before())
                .field("after", &self.root.after())
                .field("offset", &self.root.offset())
                .field("effort", &self.root.effort())
                .finish()
        }
    }

    impl<L: Label> PartialEq for Root<L> {
        fn eq(&self, other: &Root<L>) -> bool {
            self.label == other.label
                && self.root.before() == other.root.before()
                && self.root.after() == other.root.after()
                && self.root.offset() == other.root.offset()
                && self.root.effort() == other.root.effort()
        }
    }

    impl<L: Label> Eq for Root<L> {}

    impl<L: Label> Hash for Root<L> {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.label.hash(state);
            self.root.before().hash(state);
            self.root.after().hash(state);
            self.root.offset().hash(state);
            self.root.effort().hash(state);
        }
    }

    /// Caller pre-search work, tally, timing, and reduction counts folded into [`Trace::of`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Setup {
        work: work::Units,
        tally: tally::Tally,
        timing: ledger::Timing,
        reductions: Reductions,
    }

    impl Setup {
        /// Creates a setup record from pre-search work, tally, timing, and reduction counts.
        pub fn new(
            work: work::Units,
            tally: tally::Tally,
            timing: ledger::Timing,
            reductions: Reductions,
        ) -> Setup {
            Setup {
                work,
                tally,
                timing,
                reductions,
            }
        }

        /// Returns deterministic work spent during caller setup.
        pub fn work(&self) -> work::Units {
            self.work
        }

        /// Returns raw work tally counts from caller setup.
        pub fn tally(&self) -> tally::Tally {
            self.tally
        }

        /// Returns wall-clock timing spans from caller setup.
        pub fn timing(&self) -> ledger::Timing {
            self.timing
        }

        /// Returns reduction counts from caller setup.
        pub fn reductions(&self) -> Reductions {
            self.reductions
        }
    }
}

use std::time::Duration;

use milp_core::certificate::proof as core_proof;
use milp_core::control::{tally, work};
use milp_core::cut;
use milp_core::model::{level, value};
use milp_core::space::{change, lazy, record};
use milp_simplex::exact;

use crate::lex::levels;
use crate::portfolio::method;
use crate::state;

/// Trace ledger tracking counters, read-back counts, root bounds, work tallies, wall-clock
/// spans, open-node counts, and heuristic statistics for one component's shared state.
#[derive(Clone, Debug)]
pub struct Ledger {
    level: level::Id,
    counters: counters::Counters,
    read_back: record::Counters,
    roots: Vec<Root>,
    tally: tally::Tally,
    timing: Timing,
    open: Option<u64>,
    heuristics: heuristics::Heuristics,
}

impl Ledger {
    /// Creates an empty ledger initialized at `level`.
    pub fn new(level: level::Id) -> Ledger {
        Ledger {
            level,
            counters: counters::Counters::default(),
            read_back: record::Counters::default(),
            roots: Vec::new(),
            tally: tally::Tally::default(),
            timing: Timing::default(),
            open: None,
            heuristics: heuristics::Heuristics::default(),
        }
    }

    /// Returns the currently tracked level identifier.
    pub fn level(&self) -> level::Id {
        self.level
    }

    /// Returns the accumulated deterministic counters.
    pub fn counters(&self) -> counters::Counters {
        self.counters
    }

    /// Returns the read-back counters queried by solver members.
    pub fn read_back(&self) -> &record::Counters {
        &self.read_back
    }

    /// Returns recorded root LP bounds before and after cut loops.
    pub fn roots(&self) -> &[Root] {
        &self.roots
    }

    /// Returns the accumulated work tally.
    pub fn tally(&self) -> tally::Tally {
        self.tally
    }

    /// Adds `tally` into the accumulated work tally.
    pub fn count(&mut self, tally: tally::Tally) {
        self.tally = self.tally.add(tally);
    }

    /// Returns recorded wall-clock timing spans.
    pub fn timing(&self) -> Timing {
        self.timing
    }

    /// Merges `timing` spans into the ledger.
    pub fn time(&mut self, timing: Timing) {
        self.timing = self.timing.add(timing);
    }

    /// Returns the heuristic measurement ledger.
    pub fn heuristics(&self) -> heuristics::Heuristics {
        self.heuristics
    }

    /// Returns the last reported count of open tree nodes at the running level.
    pub fn open(&self) -> Option<u64> {
        self.open
    }

    pub(crate) fn heuristic(
        &mut self,
        change: impl FnOnce(heuristics::Heuristics) -> heuristics::Heuristics,
    ) {
        self.heuristics = change(self.heuristics);
    }

    // A new level: no nodes reported at it yet.
    pub(crate) fn switched(&mut self, level: level::Id) {
        self.level = level;
        self.open = None;
    }

    pub(crate) fn outstanding(&mut self, open: Option<u64>) {
        self.open = open;
    }

    // An improved incumbent, by the method that found it.
    pub(crate) fn found(&mut self, by: method::Kind) {
        self.counters = self.counters.found(by);
    }

    // A fixing the shared state took in at the running level.
    pub(crate) fn fixing(&mut self) {
        self.fixed(1);
    }

    // The running level's root LP, solved.
    fn root(
        &mut self,
        before: exact::Value,
        offset: i128,
        effort: record::Effort,
        (held, classed): (bool, bool),
    ) {
        self.heuristics = self.heuristics.rooted(held, classed);
        self.roots
            .push(Root::new(self.level, before, offset, effort));
    }

    // Where the running level root's cut loop has taken its bound so far.
    fn reach(&mut self, after: exact::Value) {
        let level = self.level;
        if let Some(root) = self.roots.iter_mut().find(|root| root.level() == level) {
            *root = root.cut(after);
        }
    }

    // What the running level root's cut loop appended, rounds and slack cuts.
    fn cut(&mut self, cuts: cut::Cuts) {
        self.counters = self.counters.cut(cuts);
    }

    // One of the methods' events, counted in the trace.
    fn counted(&mut self, counted: impl FnOnce(counters::Counters) -> counters::Counters) {
        self.counters = counted(self.counters);
    }

    fn node(&mut self, pivots: u64, warmth: record::Warmth, depth: u32) {
        self.counters = self.counters.node(pivots, warmth, depth);
        self.read_back = self.read_back.node(pivots, warmth);
    }

    // Bound changes from reduced costs at a node, which the node's subtree keeps.
    fn fixed(&mut self, count: u64) {
        self.counters = self.counters.fixed(count);
    }
}

/// Caller-supplied ranking, participation, and event hooks attached to a component's state.
pub trait Hook {
    /// Domain-specific feasible witness type.
    type Witness;
    /// Total witness ranking order at a level (smaller is better).
    type Rank: Ord;

    /// Ranks `witness` at `level`, returning `None` if it has no value there.
    fn rank(&self, witness: &Self::Witness, level: level::Id) -> Option<Self::Rank>;

    /// Extracts the exact objective value from a witness's `rank`.
    fn value(&self, rank: &Self::Rank) -> value::Value;

    /// Reports whether `witness` participates in a `Combine::Max` objective level.
    fn participation(&self, witness: &Self::Witness) -> levels::Participation;

    /// Optional callback invoked after switching to `level`.
    fn switched(&mut self, _level: level::View) {}

    /// Optional callback invoked after `by` improves the incumbent at `level` to `value`.
    fn found(&mut self, _by: method::Kind, _level: level::Id, _value: value::Value) {}

    /// Optional callback invoked after proving `bound` at `level`.
    fn proved(&mut self, _level: level::Id, _bound: core_proof::Proven) {}

    /// Optional callback invoked after applying bound `change` at `level`.
    fn fixed(&mut self, _level: level::Id, _change: change::Change) {}

    /// Optional callback invoked after `level`'s root LP is solved for the first time.
    fn solved_root(&mut self, _level: level::Id) {}

    /// Optional callback invoked when a lazy family rejects a candidate.
    fn rejected(&mut self, _source: lazy::Source, _family: lazy::Id, _rows: u64) {}
}

/// Reports whether a component's domain has observed a level's root LP solved.
pub trait Rooted {
    /// Returns `true` when `level`'s root LP has been solved.
    fn rooted(&self, level: level::Id) -> bool;
}

/// Histogram summing a quantity across seven logarithmic tree-depth bands
/// (`0`, `1`, `2..=3`, `4..=7`, `8..=15`, `16..=31`, `>= 32`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Depths {
    bands: [u64; 7],
}

impl Depths {
    /// Number of depth bands tracked.
    pub const BANDS: usize = 7;

    /// Returns the total recorded in depth `band` (zero out of range).
    pub fn band(&self, band: usize) -> u64 {
        self.bands.get(band).copied().unwrap_or(0)
    }

    /// Returns the saturating sum across all depth bands.
    pub fn total(&self) -> u64 {
        self.bands
            .iter()
            .fold(0, |sum, band| sum.saturating_add(*band))
    }

    /// Returns the band-wise saturating sum of `self` and `other`.
    #[expect(
        clippy::should_implement_trait,
        reason = "it saturates, which an `Add` impl would hide"
    )]
    pub fn add(self, other: Depths) -> Depths {
        let mut bands = self.bands;
        for (band, theirs) in bands.iter_mut().zip(other.bands) {
            *band = band.saturating_add(theirs);
        }

        Depths { bands }
    }

    pub(crate) fn at(self, depth: u32, amount: u64) -> Depths {
        let band = match depth {
            0 => 0,
            1 => 1,
            2..=3 => 2,
            4..=7 => 3,
            8..=15 => 4,
            16..=31 => 5,
            _ => 6,
        };
        let mut bands = self.bands;
        if let Some(slot) = bands.get_mut(band) {
            *slot = slot.saturating_add(amount);
        }

        Depths { bands }
    }
}

/// Root LP bound record for one level before and after the root cutting-plane loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Root {
    level: level::Id,
    before: exact::Value,
    after: exact::Value,
    offset: i128,
    effort: record::Effort,
}

impl Root {
    /// Returns the level identifier.
    pub fn level(&self) -> level::Id {
        self.level
    }

    /// Returns the exact root LP bound before cutting planes (excluding offset).
    pub fn before(&self) -> exact::Value {
        self.before
    }

    /// Returns the exact root LP bound after cutting planes (excluding offset).
    pub fn after(&self) -> exact::Value {
        self.after
    }

    /// Returns the level's constant objective offset.
    pub fn offset(&self) -> i128 {
        self.offset
    }

    /// Returns the LP solve effort (pivots and chunks) spent solving the root LP.
    pub fn effort(&self) -> record::Effort {
        self.effort
    }

    pub(crate) fn new(
        level: level::Id,
        before: exact::Value,
        offset: i128,
        effort: record::Effort,
    ) -> Root {
        Root {
            level,
            before,
            after: before,
            offset,
            effort,
        }
    }

    pub(crate) fn cut(self, after: exact::Value) -> Root {
        Root { after, ..self }
    }
}

/// Last-level tie-break search work summary for one case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tie {
    proved_at: work::Units,
    work: work::Units,
}

impl Tie {
    /// Computes the tie-search summary from `search` at total work `spent`, returning `None` if
    /// the case never entered the tied state.
    pub fn of(search: state::TieSearch, spent: work::Units) -> Option<Tie> {
        Some(Tie {
            proved_at: search.proved_at()?,
            work: search.after(spent)?,
        })
    }

    /// Returns the work mark at which optimal value was first proved with ties unresolved.
    pub fn proved_at(&self) -> work::Units {
        self.proved_at
    }

    /// Returns the deterministic work spent searching ties after `proved_at`.
    pub fn work(&self) -> work::Units {
        self.work
    }
}

/// Wall-clock overrun spans bounding how far a solve can run past its safety-net deadline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Timing {
    setup: Duration,
    action: Duration,
    after: Duration,
}

impl Timing {
    /// Creates a [`Timing`] recording a setup span of `span`.
    pub fn setup_took(span: Duration) -> Timing {
        Timing {
            setup: span,
            ..Timing::default()
        }
    }

    /// Creates a [`Timing`] recording an action span of `span`.
    pub fn action_took(span: Duration) -> Timing {
        Timing {
            action: span,
            ..Timing::default()
        }
    }

    /// Creates a [`Timing`] recording post-firing span `span`.
    pub fn after_took(span: Duration) -> Timing {
        Timing {
            after: span,
            ..Timing::default()
        }
    }

    /// Returns the longest setup span observed.
    pub fn setup(&self) -> Duration {
        self.setup
    }

    /// Returns the longest single action span observed.
    pub fn action(&self) -> Duration {
        self.action
    }

    /// Returns the total time spent in component runs starting after the safety net fired.
    pub fn after(&self) -> Duration {
        self.after
    }

    /// Combines two [`Timing`] values by taking max `setup`/`action` and saturating sum `after`.
    #[expect(
        clippy::should_implement_trait,
        reason = "the longest spans take the maximum, which is no sum"
    )]
    pub fn add(self, other: Timing) -> Timing {
        Timing {
            setup: self.setup.max(other.setup),
            action: self.action.max(other.action),
            after: self.after.saturating_add(other.after),
        }
    }
}

/// Source that proved a solve's terminal claim.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Proof {
    /// Proved by a portfolio method.
    Method(method::Kind),
    /// Proved purely by pre-search reductions before any component ran.
    Reduction,
}

/// Reason a level or split piece ended its opening round without an incumbent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reason {
    /// No Lagrangian member was present.
    Absent,
    /// Lagrangian member was unsuited to the level.
    Unsuited,
    /// Lagrangian member declined its opening slice.
    Declined,
    /// Greedy evaluation failed to yield a feasible incumbent.
    Greedy,
    /// The piece proved infeasible before the opening round completed.
    Infeasible,
}

impl Reason {
    /// All opening-round miss reasons in canonical order.
    pub const ALL: [Reason; 5] = [
        Reason::Absent,
        Reason::Unsuited,
        Reason::Declined,
        Reason::Greedy,
        Reason::Infeasible,
    ];

    /// Returns the stable `snake_case` name for this reason.
    pub fn name(self) -> &'static str {
        match self {
            Reason::Absent => "absent",
            Reason::Unsuited => "unsuited",
            Reason::Declined => "declined",
            Reason::Greedy => "greedy",
            Reason::Infeasible => "infeasible",
        }
    }

    pub(crate) fn index(self) -> usize {
        match self {
            Reason::Absent => 0,
            Reason::Unsuited => 1,
            Reason::Declined => 2,
            Reason::Greedy => 3,
            Reason::Infeasible => 4,
        }
    }
}
