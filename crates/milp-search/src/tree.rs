//! Top-level branch-and-bound search method implementing [`milp_core::space::method::Method`].
//!
//! # References
//!
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems. Econometrica 28(3):497-520.
//! - J. T. Linderoth, M. W. P. Savelsbergh (1999). A computational study of search strategies for mixed integer programming. INFORMS Journal on Computing 11(2):173-187.

pub mod diving;
pub mod holdout;
pub mod process;
pub mod propagate;
pub mod pump;
pub(crate) mod root;
pub mod settings;
pub mod settle;
pub mod shadow;
pub mod visit;

mod advance;
mod begin;
pub(crate) mod hold_probe;
pub(crate) mod opening;
pub(crate) mod plunge;
pub(crate) mod stage;
pub(crate) mod tie;
pub(crate) mod walk;

#[cfg(test)]
mod tests;

use milp_core::certificate::proof;
use milp_core::control::{memory, stop, tally, work};
use milp_core::cut::{self, local, separation};
use milp_core::invariant;
use milp_core::lp::{self, boxes, change, chunk, column, formulation};
use milp_core::model::{level, row, value};
use milp_core::space::{
    self, fixing as core_fixing, method, node as core_node, point, shared, start as core_start,
};
use milp_simplex::row as engine_row;

use crate::branch::pseudocost;
use crate::conflict::clause;
use crate::effort;
use crate::node::{self, bound, path, pending, queue};
use crate::tree::settings::tree as setting;
use crate::tree::settings::tree_memory;

/// Best-bound branch-and-bound search over a mixed-integer program, one tree per lexicographic
/// level, with plunging and resumable work-metered slices.
///
/// The search forms its problem lazily on its first slice via the closure passed to
/// [`Search::new`]. Each level opens with its root LP, a rounding dive, and optional cut loop
/// before opening its node tree. Pseudocosts carry across levels.
pub struct Search<F, A> {
    spec: SearchSpec,
    stage: stage::Stage<F, A>,
    begun: Begun,
    carry: SearchCarry,
}

// Outcome of one action on a level's opening or open tree.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Acted {
    Ran {
        units: work::Units,
        apart: work::Units,
    },
    Yielded(work::Units),
    Stopped(stop::Cause),
}

// Deferred structural propagation store waiting for tree opening (or node threshold).
pub(crate) struct PendingStore {
    pub(crate) base: Box<boxes::Boxes>,
    pub(crate) root: Option<Box<boxes::Boxes>>,
    pub(crate) min_nodes: u64,
}

/// Action kind inside the post-(Root LP + Round-1 Cuts) early root primal sprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SprintAction {
    FirstPoint,
    FastDive,
    ShortJump,
}

// Whether a level has been begun on the search's engine.
pub(crate) enum Begun {
    Idle,
    Level {
        held: lp::Mark,
        opening: Box<opening::Opening>,
        closing: Option<Box<closing::Closing>>,
        pending_store: Option<PendingStore>,
    },
}

impl<F, A> Search<F, A>
where
    F: FnMut() -> Result<method::Formed<A>, invariant::Error>,
    A: lowered::Lowered,
{
    /// Creates a search that forms its problem on the first slice using `form` and `constants`.
    pub fn new(form: F, constants: constants::Constants) -> Search<F, A> {
        Search {
            spec: SearchSpec {
                given: constants,
                constants,
            },
            stage: stage::Stage::Pending(form),
            begun: Begun::Idle,
            carry: SearchCarry {
                applied: 0,
                pseudocosts: pseudocost::Pseudocosts::default(),
                vub_rows: holdout::Count::default(),
                cuts: cut::PoolRef::new(0),
                debt: tally::Debt::default(),
                sprint: RootSprint::Pending { level: None },
            },
        }
    }

    /// Returns whether the active level's tree is exhausted (every node settled, none stuck).
    pub fn exhausted(&self) -> bool {
        self.tree().is_some_and(Tree::exhausted)
    }

    /// Returns the active level's open search tree, or `None` before the tree opens.
    pub fn tree(&self) -> Option<&Tree> {
        match &self.begun {
            Begun::Level { opening, .. } => match opening.phase() {
                opening::Phase::Open(tree) => Some(tree),
                _ => None,
            },
            Begun::Idle => None,
        }
    }

    /// Returns the root LP optimum point at `level` in caller column order for steering passes.
    ///
    /// Returns the settled root node's point once the tree is open and its root has settled;
    /// before that, returns the point the root LP first finished at when permitted by
    /// `settings.level.lend` and `undecided`.
    pub fn root_point(&self, level: level::Id, undecided: bool) -> Option<point::Relaxed> {
        let point = self
            .tree()
            .filter(|tree| tree.level() == level)
            .and_then(|tree| tree.root().point())
            .or_else(|| self.lent(level, undecided))?;

        Some(space::Space::point_outward(
            self.stage.domain()?,
            point.clone(),
        ))
    }

    /// Takes a node LP optimum lent at `level` for neighbourhood search in caller column order.
    pub fn node_point(&mut self, level: level::Id) -> Option<point::Relaxed> {
        let Begun::Level { opening, .. } = &mut self.begun else {
            return None;
        };
        let opening::Phase::Open(tree) = opening.phase_mut() else {
            return None;
        };
        if tree.level() != level {
            return None;
        }
        let point = tree.take_lent()?;

        Some(space::Space::point_outward(self.stage.domain()?, point))
    }

    /// Returns the root LP basis at `level` in formed-problem ids for warm-starting related solves.
    pub fn root_basis(&self, level: level::Id) -> Option<core_start::Start> {
        let Begun::Level { opening, .. } = &self.begun else {
            return None;
        };
        if opening.level() != level {
            return None;
        }
        match opening.phase() {
            opening::Phase::Open(tree) => tree.root().basis().or(opening.rooted()).cloned(),
            opening::Phase::Reading(_) | opening::Phase::Cutting(_) => opening.rooted().cloned(),
            opening::Phase::Solving { .. } => self.stage.node()?.basis(),
        }
    }

    /// Returns additional run-on work units requested past the level's share when the incumbent
    /// is within `settings.level.run_on`'s gap threshold of the proven bound.
    pub fn runs_on(&self, shared: &impl shared::Shared) -> Option<work::Units> {
        let rule = self.spec.constants.settings().level.run_on;
        if rule == settings::RunOn::Off || self.spec.constants.net().fired() {
            return None;
        }
        let Begun::Level { opening, .. } = &self.begun else {
            return None;
        };
        let level = shared.level().id();
        if opening.level() != level {
            return None;
        }
        match opening.phase() {
            opening::Phase::Solving { .. } => return None,
            opening::Phase::Open(tree) if tree.stalled() || tree.exhausted() => return None,
            opening::Phase::Open(_) | opening::Phase::Reading(_) | opening::Phase::Cutting(_) => {}
        }
        let value = shared.value().and_then(value::Value::integral)?;
        let Some(proof::Proven::Bound(bound)) = shared.bound() else {
            return None;
        };
        let bound = bound.integral()?;
        let grid = self.stage.node()?.formulation().objective(level)?.grid()?;
        if !rule.near(value, bound, grid) {
            return None;
        }
        let share = shared.share()?;
        let room = rule.room(share, shared.beyond());

        (room.get() > 0).then_some(room)
    }

    /// Returns whether the problem formation closure has not yet been invoked.
    pub fn unformed(&self) -> bool {
        matches!(self.stage, stage::Stage::Pending(_))
    }

    /// Returns whether the active level's root LP left an unasked chunk bound waiting.
    pub fn pending(&self) -> pending::Pending {
        match &self.begun {
            Begun::Level { opening, .. } => opening.pending(),
            Begun::Idle => pending::Pending::No,
        }
    }

    /// Proves and raises any pending unasked root-chunk bound at the end of a level, returning
    /// the deterministic work spent.
    ///
    /// Fails with [`invariant::Error`] if the LP engine reports a fault while asking the bound.
    pub fn close(
        &mut self,
        shared: &mut impl shared::Shared<Witness = A::Witness>,
    ) -> Result<work::Units, invariant::Error> {
        let weights = self.spec.constants.weights();
        let Some(ready) = self.stage.get() else {
            return Ok(work::Units::new(0));
        };
        let Begun::Level { opening, .. } = &mut self.begun else {
            return Ok(work::Units::new(0));
        };
        if opening.pending() == pending::Pending::No || opening.level() != shared.level().id() {
            return Ok(work::Units::new(0));
        }
        let lp = ready.lp();
        let before = lp.counters();
        let asked = opening.close(lp, shared, weights)?;
        // Outside every slice, the engine's counts and any work no charge took are settled here,
        // as a slice's end settles them, so the next slice starts its count clean.
        let (engine, unpaid) = lp.settle(weights, before);
        shared.count(engine.tally().add(tally::Tally::action(asked.add(unpaid))));

        Ok(asked.add(unpaid))
    }

    /// Returns `(sprint_budget, vertex, relaxed)` when the level is ready for an early root
    /// primal sprint (`root_sprint == On`, no incumbent held, not certified, and Root LP +
    /// Round-1 Cuts finished).
    pub(crate) fn sprint_seed(
        &mut self,
        shared: &mut impl shared::Shared,
    ) -> Option<(work::Units, lp::vertex::Vertex, point::Relaxed)> {
        if self.spec.constants.settings().level.root_sprint != crate::tree::propagate::Switch::On
            || shared.incumbent().is_some()
            || !shared.open()
            || shared.record().sink().is_some()
        {
            return None;
        }
        let ready = self.stage.get()?;
        let Begun::Level { opening, .. } = &self.begun else {
            return None;
        };
        if opening.level() != shared.level().id() || !opening.root_cuts_settled() {
            return None;
        }
        let (lp, _, _, domain) = ready.parts();
        let (vertex, relaxed) = opening.sprint_seed(lp)?;
        let outward = space::Space::point_outward(domain, relaxed);
        let mut controller =
            effort::EffortController::from_mode(self.spec.constants.settings().effort);
        controller.record_root_lp(opening.root_lp_ticks());

        Some((controller.root_sprint_budget(), vertex, outward))
    }

    /// Executes one primal-sprint step (`FirstPoint`, `FastDive`, or `ShortJump`) bounded by
    /// `cap` and honoring the active job's work limit.
    pub(crate) fn sprint_step(
        &mut self,
        shared: &mut impl shared::Shared<Witness = A::Witness>,
        vertex: &lp::vertex::Vertex,
        action: SprintAction,
        cycle: u32,
        cap: work::Units,
    ) -> Result<work::Units, invariant::Error> {
        if cap.get() == 0
            || shared.incumbent().is_some()
            || !shared.open()
            || self.spec.constants.net().fired()
        {
            return Ok(work::Units::new(0));
        }
        let Some(ready) = self.stage.get() else {
            return Ok(work::Units::new(0));
        };
        let Begun::Level { opening, .. } = &mut self.begun else {
            return Ok(work::Units::new(0));
        };
        if opening.level() != shared.level().id() {
            return Ok(work::Units::new(0));
        }
        let (lp, _, _, domain) = ready.parts();
        let context = self.spec.constants.context(domain);
        let objective = lp.formulation().objective(shared.level().id()).cloned();
        let cutoff = objective.and_then(|obj| {
            shared
                .value()
                .and_then(|val| obj.cutoff(val, shared.level().position()))
        });
        let chunk = opening.root_chunk();
        let diver = diving::Dive::new(lp, shared, cutoff, context)
            .with_pseudocosts(Some(&self.carry.pseudocosts))
            .with_chunk(chunk);
        let spent = match action {
            SprintAction::FirstPoint => {
                let mut diver = diver;
                diver.run_sprint_first_point(vertex, cycle, cap)
            }
            SprintAction::FastDive => {
                let (ran, work) = diver.run_sprint_dive(vertex, cycle, cap);
                ran?;
                work
            }
            SprintAction::ShortJump => diver.run_sprint_jump(vertex, cycle, cap),
        };
        if let opening::Phase::Open(tree) = opening.phase_mut() {
            tree.observe_progress(shared.value());
        }

        Ok(spent)
    }

    /// Runs a standalone feasibility-pump rescue pass on the active level's root LP up to `cap`
    /// work units, rewinding tree branch bounds so all global root cuts and fixings remain active.
    ///
    /// Returns the deterministic work spent, or `0` if the level already holds an incumbent, is
    /// closed, is recording proofs, or has no ready engine.
    pub fn rescue_pump(
        &mut self,
        shared: &mut impl shared::Shared<Witness = A::Witness>,
        cap: work::Units,
    ) -> Result<work::Units, invariant::Error> {
        if cap.get() == 0
            || shared.incumbent().is_some()
            || !shared.open()
            || shared.record().sink().is_some()
            || self.spec.constants.net().fired()
        {
            return Ok(work::Units::new(0));
        }
        let Some(ready) = self.stage.get() else {
            return Ok(work::Units::new(0));
        };
        let Begun::Level { opening, .. } = &mut self.begun else {
            return Ok(work::Units::new(0));
        };
        if opening.level() != shared.level().id() {
            return Ok(work::Units::new(0));
        }
        let (lp, _, _, domain) = ready.parts();
        let weights = self.spec.constants.weights();
        let before = lp.counters();
        let root_point = match opening.phase_mut() {
            opening::Phase::Open(tree) => {
                // Requeue any in-process or plunged node and detach subtree-local cuts so the
                // rewound LP holds only global root state and any later search slice stays sound.
                tree.rewind_to_root();
                lp.undo(tree.root().mark())
                    .map_err(|error| invariant::Error::engine(&"search::rescue_pump", &error))?;
                let leaving: Vec<cut::RowRef> = lp
                    .records()
                    .filter_map(|(record, _)| record.local())
                    .filter(|record| !lp.is_deactivated(cut::RowRef::Local(*record)))
                    .map(cut::RowRef::Local)
                    .collect();
                lp.deactivate(&leaving)?;
                lp.at(core_node::Lineage::default());
                tree.root().point().cloned()
            }
            opening::Phase::Reading(_) | opening::Phase::Cutting(_) => None,
            // Never run feasibility-pump rescue when the root LP itself never finished: starting
            // from scratch on an unsolved relaxation wastes effort and can trigger undecided
            // continuous completions on free-variable models.
            opening::Phase::Solving { .. } => return Ok(work::Units::new(0)),
        };
        let seed = root_point.or_else(|| opening.lent().cloned());
        let (engine, unpaid) = lp.settle(weights, before);
        if unpaid.get() > 0 || engine.tally() != tally::Tally::default() {
            shared.count(engine.tally().add(tally::Tally::action(unpaid)));
        }
        let grain = self.spec.constants.grain().units();
        let bounded = cap
            .less(unpaid)
            .min(work::Units::new(grain.get().saturating_mul(256)));
        let context = self.spec.constants.context(domain);
        let spent = pump::rescue(
            lp,
            shared,
            context,
            opening.objective(),
            seed.as_ref(),
            bounded,
        );

        Ok(unpaid.add(spent))
    }

    /// Returns the number of unsettled nodes remaining at the active level for reporting.
    pub fn outstanding(&self) -> Option<u64> {
        match &self.begun {
            Begun::Level { opening, .. } => match opening.phase() {
                opening::Phase::Open(tree) => Some(tree.outstanding()),
                _ => Some(1),
            },
            Begun::Idle => None,
        }
    }

    // The point the level's root LP first finished at, where the settings kept it: from the end of
    // that LP until the tree's root settles, in the problem's column order; under `Undecided`
    // only while the level is.
    fn lent(&self, level: level::Id, undecided: bool) -> Option<&point::Relaxed> {
        let Begun::Level { opening, .. } = &self.begun else {
            return None;
        };
        if opening.level() != level {
            return None;
        }
        if !undecided && self.spec.constants.settings().level.lend == settings::Lend::Undecided {
            return None;
        }
        match opening.phase() {
            opening::Phase::Open(_) | opening::Phase::Reading(_) | opening::Phase::Cutting(_) => {
                opening.lent()
            }
            opening::Phase::Solving { .. } => None,
        }
    }
}

impl Acted {
    pub(crate) fn ran(units: work::Units) -> Acted {
        Acted::Ran {
            units,
            apart: work::Units::new(0),
        }
    }

    pub(crate) fn units(self) -> work::Units {
        match self {
            Acted::Ran { units, .. } | Acted::Yielded(units) => units,
            Acted::Stopped(_) => work::Units::new(0),
        }
    }

    pub(crate) fn apart(self) -> work::Units {
        match self {
            Acted::Ran { apart, .. } => apart,
            Acted::Yielded(_) | Acted::Stopped(_) => work::Units::new(0),
        }
    }
}

#[derive(Clone, Copy)]
struct SearchSpec {
    given: constants::Constants,
    constants: constants::Constants,
}

/// Stage cycling inside the post-(Root LP + Round-1 Cuts) early root primal sprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SprintStage {
    FirstPoint,
    FastDive,
    RootRens,
    ShortJump,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CycleWrap {
    Same,
    Wrapped,
}

impl SprintStage {
    fn next(self) -> (SprintStage, CycleWrap) {
        match self {
            SprintStage::FirstPoint => (SprintStage::FastDive, CycleWrap::Same),
            SprintStage::FastDive => (SprintStage::RootRens, CycleWrap::Same),
            SprintStage::RootRens => (SprintStage::ShortJump, CycleWrap::Same),
            SprintStage::ShortJump => (SprintStage::FirstPoint, CycleWrap::Wrapped),
        }
    }
}

pub(crate) struct SprintCursor {
    level: level::Id,
    budget: work::Units,
    spent: work::Units,
    cycle: u32,
    stage: SprintStage,
    vertex: lp::vertex::Vertex,
    relaxed: point::Relaxed,
}

pub(crate) enum RootSprint {
    Pending { level: Option<level::Id> },
    Active(Box<SprintCursor>),
    Done { level: level::Id },
}

impl<F, A> Search<F, A>
where
    F: FnMut() -> Result<method::Formed<A>, invariant::Error>,
    A: lowered::Lowered,
{
    pub(crate) fn try_sprint_act<'r, S>(
        &mut self,
        shared: &mut S,
        mut rens: Option<
            &mut (
                     dyn FnMut(
                &mut S,
                level::Id,
                &point::Relaxed,
                work::Units,
            ) -> Result<work::Units, invariant::Error>
                         + 'r
                 ),
        >,
    ) -> Result<Option<Acted>, invariant::Error>
    where
        S: shared::Shared<Witness = A::Witness>,
    {
        let level_id = shared.level().id();
        match &self.carry.sprint {
            RootSprint::Pending { level: Some(prev) } | RootSprint::Done { level: prev }
                if *prev != level_id =>
            {
                self.carry.sprint = RootSprint::Pending {
                    level: Some(level_id),
                };
            }
            RootSprint::Active(cursor) if cursor.level != level_id => {
                self.carry.sprint = RootSprint::Pending {
                    level: Some(level_id),
                };
            }
            _ => {}
        }
        if matches!(self.carry.sprint, RootSprint::Pending { .. })
            && let Some((budget, vertex, relaxed)) = self.sprint_seed(shared)
        {
            if budget.get() > 0 {
                self.carry.sprint = RootSprint::Active(Box::new(SprintCursor {
                    level: level_id,
                    budget,
                    spent: work::Units::new(0),
                    cycle: 0,
                    stage: SprintStage::FirstPoint,
                    vertex,
                    relaxed,
                }));
            } else {
                self.carry.sprint = RootSprint::Done { level: level_id };
            }
        }
        if !matches!(self.carry.sprint, RootSprint::Active(_)) {
            return Ok(None);
        }
        let RootSprint::Active(mut cursor) =
            std::mem::replace(&mut self.carry.sprint, RootSprint::Pending { level: None })
        else {
            return Ok(None);
        };
        if let Some(milp_core::control::job::Verdict::Stop(cause)) = shared
            .job()
            .map(|j| j.at(milp_core::control::Point::Heuristic))
        {
            self.carry.sprint = RootSprint::Done { level: level_id };
            return Ok(Some(Acted::Stopped(cause)));
        }
        if shared.incumbent().is_some() || !shared.open() || cursor.spent >= cursor.budget {
            self.carry.sprint = RootSprint::Done { level: level_id };
            return Ok(None);
        }

        let mut stage_spent = work::Units::new(0);
        for _ in 0..4 {
            if shared.incumbent().is_some()
                || !shared.open()
                || cursor.spent >= cursor.budget
                || cursor.cycle >= 4
            {
                self.carry.sprint = RootSprint::Done { level: level_id };
                break;
            }
            let room = cursor.budget.less(cursor.spent);
            let stage_cap = room.min(work::Units::new((cursor.budget.get() / 3).max(16_384)));
            let step_spent = match (cursor.stage, cursor.cycle) {
                (SprintStage::FirstPoint, 0) => self.sprint_step(
                    shared,
                    &cursor.vertex,
                    SprintAction::FirstPoint,
                    cursor.cycle,
                    stage_cap,
                )?,
                (SprintStage::FastDive, _) => self.sprint_step(
                    shared,
                    &cursor.vertex,
                    SprintAction::FastDive,
                    cursor.cycle,
                    stage_cap,
                )?,
                (SprintStage::RootRens, 0) => match rens.as_deref_mut() {
                    Some(run_rens) => run_rens(shared, level_id, &cursor.relaxed, stage_cap)?,
                    None => work::Units::new(0),
                },
                (SprintStage::ShortJump, _) => self.sprint_step(
                    shared,
                    &cursor.vertex,
                    SprintAction::ShortJump,
                    cursor.cycle,
                    stage_cap,
                )?,
                _ => work::Units::new(0),
            };
            cursor.spent = cursor.spent.add(step_spent);
            stage_spent = stage_spent.add(step_spent);
            let (next_stage, wrapped) = cursor.stage.next();
            cursor.stage = next_stage;
            if wrapped == CycleWrap::Wrapped {
                cursor.cycle = cursor.cycle.saturating_add(1);
            }
            if stage_spent.get() > 0 || shared.incumbent().is_some() {
                break;
            }
        }
        if matches!(self.carry.sprint, RootSprint::Pending { .. }) {
            if shared.incumbent().is_some()
                || !shared.open()
                || cursor.spent >= cursor.budget
                || cursor.cycle >= 4
                || stage_spent.get() == 0
            {
                self.carry.sprint = RootSprint::Done { level: level_id };
            } else {
                self.carry.sprint = RootSprint::Active(cursor);
            }
        }
        if stage_spent.get() > 0 {
            return Ok(Some(Acted::ran(stage_spent)));
        }

        Ok(None)
    }
}

struct SearchCarry {
    applied: usize,
    pseudocosts: pseudocost::Pseudocosts,
    vub_rows: holdout::Count,
    cuts: cut::PoolRef,
    debt: tally::Debt,
    sprint: RootSprint,
}

pub(crate) mod account {
    //! Byte accounting for an active level search tree.
    //!
    //! # References
    //!
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::collections::BTreeMap;

    use milp_core::control::{job, memory};
    use milp_core::model::value;
    use milp_core::space::node as core_node;

    use crate::node::{self, footprint, warm};

    /// Running byte account for a single level's search tree.
    ///
    /// Tracks per-node storage for every live node (queued, plunge next, and in-process), charges
    /// each shared warm start and ancestor lineage link once across all holders, accounts for
    /// stuck bounds, and reports snapshots to the job's memory frame.
    #[derive(Debug, Default)]
    pub struct Account {
        totals: Totals,
        holdings: SharedHoldings,
        telemetry: Telemetry,
    }

    #[derive(Debug, Default)]
    struct Totals {
        live: memory::Shape,
        stuck: u64,
        shared: memory::Shape,
    }

    #[derive(Debug, Default)]
    struct SharedHoldings {
        warm: BTreeMap<warm::Id, WarmHold>,
        lineages: BTreeMap<core_node::NodeId, LineageHold>,
    }

    #[derive(Debug, Default)]
    struct Telemetry {
        share: Option<memory::Share>,
        peak: u64,
        peak_shape: memory::Shape,
    }

    #[derive(Clone, Copy, Debug)]
    struct WarmHold {
        holders: u32,
        statuses: u64,
        weights: u64,
    }

    #[derive(Clone, Copy, Debug)]
    struct LineageHold {
        holders: u32,
        charge: u64,
    }

    impl Account {
        /// Accounts for `node` entering the tree's live storage.
        pub fn enter(&mut self, node: &node::Node) {
            self.totals.live = self.totals.live.plus(footprint::Footprint::parts(node));
            for (fork, length) in node.lineage().shared() {
                let charge = footprint::Footprint::LINK
                    .saturating_mul(u64::try_from(length).unwrap_or(u64::MAX));
                let hold = self
                    .holdings
                    .lineages
                    .entry(fork)
                    .or_insert(LineageHold { holders: 0, charge });
                if hold.holders == 0 {
                    self.totals.shared = self.totals.shared.plus(Account::linked(hold.charge));
                }
                hold.holders = hold.holders.saturating_add(1);
            }
            let Some(warm) = node.warm() else {
                return;
            };
            let (statuses, weights) = warm.parts();
            let hold = self.holdings.warm.entry(warm.id()).or_insert(WarmHold {
                holders: 0,
                statuses,
                weights,
            });
            if hold.holders == 0 {
                self.totals.shared = self
                    .totals
                    .shared
                    .plus(Account::warmth(hold.statuses, hold.weights));
            }
            hold.holders = hold.holders.saturating_add(1);
        }

        /// Releases `node` from the tree's live storage.
        pub fn leave(&mut self, node: &node::Node) {
            self.totals.live = self.totals.live.minus(footprint::Footprint::parts(node));
            for (fork, _) in node.lineage().shared() {
                if let Some(hold) = self.holdings.lineages.get_mut(&fork) {
                    hold.holders = hold.holders.saturating_sub(1);
                    if hold.holders == 0 {
                        let charge = hold.charge;
                        self.totals.shared = self.totals.shared.minus(Account::linked(charge));
                        self.holdings.lineages.remove(&fork);
                    }
                }
            }
            let Some(warm) = node.warm() else {
                return;
            };
            if let Some(hold) = self.holdings.warm.get_mut(&warm.id()) {
                hold.holders = hold.holders.saturating_sub(1);
                if hold.holders == 0 {
                    let (statuses, weights) = (hold.statuses, hold.weights);
                    self.totals.shared =
                        self.totals.shared.minus(Account::warmth(statuses, weights));
                    self.holdings.warm.remove(&warm.id());
                }
            }
        }

        /// Charges `count` newly stuck node bounds.
        pub fn stick(&mut self, count: usize) {
            let added = footprint::Footprint::STUCK
                .saturating_mul(u64::try_from(count).unwrap_or(u64::MAX));
            self.totals.stuck = self.totals.stuck.saturating_add(added);
        }

        /// Returns the total live bytes currently accounted for by this tree.
        pub fn bytes(&self) -> memory::Bytes {
            memory::Bytes::new(
                self.totals
                    .live
                    .bytes()
                    .saturating_add(self.totals.stuck)
                    .saturating_add(self.totals.shared.bytes()),
            )
        }

        /// Returns the breakdown of live bytes, tagging whether an incumbent `held` exists.
        pub fn shape(&self, held: Option<value::Value>) -> memory::Shape {
            memory::Shape {
                stuck: self.totals.stuck,
                held: u64::from(held.is_some()),
                ..self.totals.live.plus(self.totals.shared)
            }
        }

        /// Returns the peak byte count observed at a report and its component shape.
        pub fn peak(&self) -> (memory::Bytes, memory::Shape) {
            (
                memory::Bytes::new(self.telemetry.peak),
                self.telemetry.peak_shape,
            )
        }

        /// Resets live byte holdings to zero while retaining peak telemetry and the job share handle.
        pub fn emptied(&mut self) {
            let mut share = self.telemetry.share.take();
            if let Some(share) = share.as_mut() {
                share.set(memory::Bytes::new(0), memory::Shape::default());
            }
            *self = Account {
                totals: Totals::default(),
                holdings: SharedHoldings::default(),
                telemetry: Telemetry {
                    share,
                    peak: self.telemetry.peak,
                    peak_shape: self.telemetry.peak_shape,
                },
            };
        }

        /// Recomputes live bytes from scratch across `nodes` and `stuck` bounds for testing checks.
        #[cfg(any(test, feature = "testing"))]
        #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
        pub fn counted<'n>(
            nodes: impl Iterator<Item = &'n node::Node>,
            stuck: usize,
        ) -> memory::Bytes {
            let mut account = Account::default();
            for node in nodes {
                account.enter(node);
            }
            account.stick(stuck);

            account.bytes()
        }

        /// Reports the tree's bytes and plunge statistics to `job`'s memory frame, returning whether
        /// the frame now exceeds its hard budget.
        pub fn report(
            &mut self,
            job: Option<&job::Job>,
            held: Option<value::Value>,
            plunges: memory::Plunges,
        ) -> bool {
            let bytes = self.bytes();
            let shape = self.shape(held);
            if bytes.get() > self.telemetry.peak {
                self.telemetry.peak = bytes.get();
                self.telemetry.peak_shape = shape;
            }
            let Some(job) = job else {
                return false;
            };
            let share = self.telemetry.share.get_or_insert_with(|| job.share());
            share.set(bytes, shape);
            share.plunged(plunges);

            share.frame().over()
        }

        /// Records the point at which the tree switched to depth-first ordering in the job's frame.
        pub fn switched(&self, switched: memory::Switched) {
            if let Some(share) = &self.telemetry.share {
                share.switch(switched);
            }
        }

        fn linked(links: u64) -> memory::Shape {
            memory::Shape {
                links,
                ..memory::Shape::default()
            }
        }

        fn warmth(statuses: u64, weights: u64) -> memory::Shape {
            memory::Shape {
                statuses,
                weights,
                ..memory::Shape::default()
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::control::{job, memory, work};

        use crate::tree::account;

        #[test]
        fn an_emptied_account_gives_its_bytes_back_and_passes_each_plunge_to_the_frame_once() {
            let job = job::Job::new(work::Limit::Off, Some(memory::Bytes::new(1 << 20)));
            let plunges = memory::Plunges {
                count: 3,
                nodes: 12,
                longest: 7,
                unheld: 2,
            };
            let mut account = account::Account::default();
            account.stick(4);
            assert!(!account.report(Some(&job), None, plunges));
            assert!(job.frame().live().get() > 0);

            account.emptied();
            assert_eq!(job.frame().live(), memory::Bytes::new(0));
            assert!(!account.report(Some(&job), None, plunges));
            assert_eq!(job.frame().plunges(), plunges);
            assert_eq!(job.frame().live(), memory::Bytes::new(0));
        }
    }
}

mod dive_cursor {
    //! Per-tree diving ledger and cached column lock summary kept beside the tree so child dives reuse lock counts in O(1) without growing `Tree`.

    use std::sync::Arc;

    use milp_core::model::problem;

    use crate::tree::diving::strategy;

    #[derive(Debug, Default)]
    pub(super) struct DiveState {
        ledger: strategy::DiveLedger,
        summary: Option<Arc<strategy::ColumnSummary>>,
    }

    impl super::Tree {
        /// Returns the tree's deterministic multi-strategy diving ledger.
        pub fn dive_ledger(&self) -> &strategy::DiveLedger {
            &self.metrics.diving.ledger
        }

        /// Returns a mutable reference to the tree's deterministic multi-strategy diving ledger.
        pub fn dive_ledger_mut(&mut self) -> &mut strategy::DiveLedger {
            &mut self.metrics.diving.ledger
        }

        pub(crate) fn dive_summary(
            &mut self,
            problem: &problem::MipProblem,
        ) -> Arc<strategy::ColumnSummary> {
            let level = self.spec.level;
            Arc::clone(self.metrics.diving.summary.get_or_insert_with(|| {
                Arc::new(strategy::ColumnSummary::from_problem(problem, level))
            }))
        }
    }
}
mod metrics {
    //! Keep node-lending gates, plunge statistics, and spent-work accounting in a cohesive submodule, because keeping tree traversal separate from per-level metric helpers keeps both files concise.

    use milp_core::control::{memory, work};
    use milp_core::model::{ratio, value};
    use milp_core::space::point;

    use crate::tree::settings::tree as setting;
    use crate::tree::{self, DuePolicy, RinsCadence, RinsGate, approach};

    impl tree::Due {
        /// Observes node `nodes` at incumbent `value`, lending `point()` when `settings`' gate opens.
        pub(crate) fn read(
            &mut self,
            settings: setting::Tree,
            nodes: u64,
            value: Option<value::Value>,
            lends: tree::Lends,
            policy: DuePolicy,
            point: impl FnOnce() -> point::Relaxed,
        ) {
            let setting::Tree::Rins {
                period,
                min_nodes,
                wait,
                ..
            } = settings
            else {
                return;
            };
            let opened = *self.opened.get_or_insert(nodes);
            if self.seen != value {
                self.seen = value;
                self.changed = nodes;
            }
            if value.is_none() || lends == tree::Lends::No || nodes < self.next {
                return;
            }
            let counted = nodes.saturating_sub(opened);
            let since = nodes.saturating_sub(self.changed);
            let (min_req, wait_req) = match policy.gate {
                RinsGate::Early => (
                    min_nodes.get().map_or(0, u64::from).min(2),
                    wait.get().map_or(0, u64::from).min(1),
                ),
                RinsGate::Standard => (
                    min_nodes.get().map_or(0, u64::from),
                    wait.get().map_or(0, u64::from),
                ),
            };
            if counted < min_req || since < wait_req {
                return;
            }

            self.lent = Some(point());
            self.next = match period.get() {
                None | Some(0) => u64::MAX,
                Some(period) => {
                    let step = match policy.cadence {
                        RinsCadence::TightGap => u64::from(period / 2).max(1),
                        RinsCadence::Standard => u64::from(period),
                    };
                    nodes.saturating_add(step)
                }
            };
        }

        /// Observes a no-incumbent node at `nodes`, lending `point()` on `settings`' periodic schedule.
        pub fn read_rens(
            &mut self,
            settings: setting::TreeRens,
            nodes: u64,
            lends: tree::Lends,
            point: impl FnOnce() -> point::Relaxed,
        ) {
            let setting::TreeRens::Periodic {
                start,
                period,
                max_runs,
                ..
            } = settings
            else {
                return;
            };
            if lends == tree::Lends::No || self.rens_runs >= max_runs {
                return;
            }
            let target = match self.rens_runs {
                0 => start.get().map_or(0, u64::from),
                _ => self.rens_next,
            };
            if nodes < target {
                return;
            }
            self.lent = Some(point());
            let step = u64::from(period.get().unwrap_or(16))
                .saturating_mul(1_u64 << self.rens_runs.min(4));
            self.rens_runs = self.rens_runs.saturating_add(1);
            self.rens_next = nodes.saturating_add(step.max(1));
        }

        /// Returns whether a lent optimum is waiting to be consumed.
        pub fn lending(&self) -> bool {
            self.lent.is_some()
        }

        /// Takes the waiting lent optimum, leaving none behind.
        pub fn take(&mut self) -> Option<point::Relaxed> {
            self.lent.take()
        }

        pub(crate) fn lend_adaptive(&mut self, point: point::Relaxed) {
            self.lent = Some(point);
        }

        pub(crate) fn rens_runs(&self) -> u32 {
            self.rens_runs
        }

        pub(crate) fn lend_rens_adaptive(&mut self, point: point::Relaxed) {
            self.lent = Some(point);
            self.rens_runs = self.rens_runs.saturating_add(1);
        }
    }

    impl tree::Plunging {
        /// Updates plunge counters after taking a node via `approach` with incumbent `held`.
        pub fn took(&mut self, approach: approach::Approach, held: Option<value::Value>) {
            let begun = matches!(approach, approach::Approach::Jump);
            let done = match begun {
                true => memory::Plunges {
                    count: self.done.count.saturating_add(1),
                    longest: self.done.longest.max(self.current),
                    unheld: self.done.unheld.saturating_add(u64::from(held.is_none())),
                    ..self.done
                },
                false => self.done,
            };
            let current = match begun {
                true => 1,
                false => self.current.saturating_add(1),
            };

            *self = tree::Plunging {
                done: memory::Plunges {
                    nodes: done.nodes.saturating_add(1),
                    ..done
                },
                current,
            };
        }

        /// Returns the accumulated plunge summary, including the plunge currently underway.
        pub fn plunges(&self) -> memory::Plunges {
            memory::Plunges {
                longest: self.done.longest.max(self.current),
                ..self.done
            }
        }
    }

    impl tree::Spent {
        /// Creates a spent-work record from explicit node, probe, and cut-round work totals.
        pub fn new(nodes: work::Units, probes: work::Units, cuts: work::Units) -> tree::Spent {
            tree::Spent {
                nodes,
                probes,
                cuts,
            }
        }

        /// Adds `units` of node-action work.
        pub fn acted(self, units: work::Units) -> tree::Spent {
            tree::Spent {
                nodes: self.nodes.add(units),
                ..self
            }
        }

        /// Adds `units` of strong-branching probe work.
        pub fn probed(self, units: work::Units) -> tree::Spent {
            tree::Spent {
                probes: self.probes.add(units),
                ..self
            }
        }

        /// Adds `units` of node cut-round work.
        pub fn cut(self, units: work::Units) -> tree::Spent {
            tree::Spent {
                cuts: self.cuts.add(units),
                ..self
            }
        }

        /// Returns total node-action work recorded so far.
        pub fn node_work(self) -> work::Units {
            self.nodes
        }

        /// Returns whether probe work has reached `share` of total node-action work.
        pub fn probes_reach(self, share: ratio::Ratio) -> bool {
            let probes = u128::from(self.probes.get());
            let nodes = u128::from(self.nodes.get());

            nodes > 0
                && probes.saturating_mul(u128::from(share.denominator().get()))
                    >= nodes.saturating_mul(u128::from(share.numerator()))
        }

        /// Returns whether node cut-round work has reached `numerator / denominator` of node work.
        pub fn cuts_reach(self, numerator: u32, denominator: u32) -> bool {
            let cuts = u128::from(self.cuts.get());
            let nodes = u128::from(self.nodes.get());

            nodes > 0
                && cuts.saturating_mul(u128::from(denominator))
                    >= nodes.saturating_mul(u128::from(numerator))
        }
    }
}
mod propagation {
    //! Per-tree propagation fixpoint slots tracking current, arriving, plunge, and sibling nodes, because incremental row propagation needs O(1) fixpoint handoff without growing `Node`.

    use crate::tree::root;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) struct PropagationState {
        current: Option<root::Fixpoint>,
        arriving: Option<root::Fixpoint>,
        plunge: Option<root::Fixpoint>,
        sibling: Option<root::Fixpoint>,
    }

    impl PropagationState {
        pub(super) fn on_dive(&mut self) {
            let parent = self.current.take();
            self.plunge = parent;
            self.sibling = parent;
        }

        pub(super) fn on_resume(&mut self) -> Option<root::Fixpoint> {
            self.sibling.take()
        }

        pub(super) fn set_plunge(&mut self, fixpoint: Option<root::Fixpoint>) {
            self.plunge = fixpoint;
        }

        pub(super) fn take_plunge(&mut self) {
            self.arriving = self.plunge.take();
        }

        pub(super) fn take_sibling(&mut self) {
            self.arriving = self.sibling.take();
        }

        pub(super) fn clear_arriving(&mut self) {
            self.arriving = None;
        }

        pub(super) fn reset(&mut self) {
            *self = PropagationState::default();
        }
    }

    impl super::Tree {
        pub(crate) fn record_root_fixpoint(&mut self, fixpoint: root::Fixpoint) {
            self.spec.root.record_fixpoint(fixpoint);
        }

        pub(crate) fn take_arriving_fixpoint(&mut self) -> Option<root::Fixpoint> {
            self.frontier.propagation.arriving.take()
        }

        pub(crate) fn current_fixpoint(&self) -> Option<root::Fixpoint> {
            self.frontier.propagation.current
        }

        pub(crate) fn set_current_fixpoint(&mut self, fixpoint: Option<root::Fixpoint>) {
            self.frontier.propagation.current = fixpoint;
        }

        pub(crate) fn clear_current_fixpoint(&mut self) {
            self.frontier.propagation.current = None;
        }

        pub(crate) fn reset_propagation_fixpoint(&mut self) {
            self.frontier.propagation.reset();
            self.spec.root.clear_fixpoint();
        }
    }
}
mod storage {
    //! Open-node queue operations, memory-pressure switching, plunging state, and bound reporting separated from core tree setup and rerooting.

    use milp_core::certificate::proof;
    use milp_core::control::{job, memory};
    use milp_core::model::{ratio, value};

    use crate::node::{self, bound, fork, queue};
    #[cfg(any(test, feature = "testing"))]
    use crate::tree::account;
    use crate::tree::approach;
    #[cfg(any(test, feature = "testing"))]
    use crate::tree::process;
    use crate::tree::settings::tree_memory;

    impl super::Tree {
        /// Returns the number of open nodes currently stored in the priority queue.
        pub fn open(&self) -> usize {
            self.frontier.queue.len()
        }

        /// Returns the total count of unsettled nodes (queued, plunge next, in-process, and stuck).
        pub fn outstanding(&self) -> u64 {
            let queued = u64::try_from(self.frontier.queue.len()).unwrap_or(u64::MAX);
            let stuck = u64::try_from(self.frontier.stuck.len()).unwrap_or(u64::MAX);

            queued
                .saturating_add(u64::from(self.frontier.next.is_some()))
                .saturating_add(u64::from(self.frontier.in_process.is_some()))
                .saturating_add(stuck)
        }

        /// Materializes the two child nodes of `fork` in creation order and tracks copied path entries.
        pub fn children(&mut self, fork: &fork::Fork) -> [node::Node; 2] {
            let children = fork.children(self.frontier.created);
            self.frontier.created += 2;
            self.frontier.copied = children
                .iter()
                .map(|child| {
                    let (narrow, wide) = child.path().widths();
                    u64::try_from(
                        child
                            .path()
                            .len()
                            .saturating_add(narrow)
                            .saturating_add(wide),
                    )
                    .unwrap_or(u64::MAX)
                })
                .fold(self.frontier.copied, u64::saturating_add);
            children
        }

        /// Inserts `node` into the open-node queue, shedding its warm start if configured.
        pub fn push(&mut self, node: node::Node) {
            let node = match self.spec.memory.warm {
                tree_memory::WarmPart::Unstored => node.shed(),
                tree_memory::WarmPart::Kept
                | tree_memory::WarmPart::BelowSoft
                | tree_memory::WarmPart::Never => node,
            };
            self.metrics.account.enter(&node);
            self.frontier.queue.push(node);
        }

        /// Schedules `node` as the immediate next plunge target and remembers `sibling` in the queue.
        pub fn dive(&mut self, node: node::Node, sibling: approach::Sibling) {
            self.metrics.account.enter(&node);
            if let Some(replaced) = self.frontier.next.take() {
                self.metrics.account.leave(replaced.node());
            }
            self.frontier.propagation.on_dive();
            self.frontier.next = Some(approach::Next::new(node, approach::Approach::Plunge));
            self.frontier.sibling = Some(sibling);
        }

        /// Returns the held plunge sibling if it is still open in the queue.
        pub fn sibling(&self) -> Option<&node::Node> {
            self.frontier
                .sibling
                .and_then(|sibling| self.frontier.queue.get(sibling.key()))
        }

        /// Promotes the held plunge sibling to be the next node visited, if still open.
        pub fn resume(&mut self) {
            let Some(sibling) = self.frontier.sibling.take() else {
                return;
            };
            let parent = self.frontier.propagation.on_resume();
            if let Some(node) = self.frontier.queue.take(sibling.key()) {
                self.frontier.propagation.set_plunge(parent);
                if let Some(replaced) = self
                    .frontier
                    .next
                    .replace(approach::Next::new(node, sibling.approach()))
                {
                    self.metrics.account.leave(replaced.node());
                }
            }
        }

        /// Takes the next node to visit (plunge target first, otherwise best open node) and records
        /// plunge telemetry.
        pub fn take(&mut self, held: Option<value::Value>) -> Option<approach::Next> {
            let next = self.taken()?;
            self.metrics.plunging.took(next.approach(), held);

            Some(next)
        }

        /// Records an unsettled node `bound` as stuck so the tree's lower bound stays sound.
        pub fn stick(&mut self, bound: bound::Bound) {
            self.metrics.account.stick(1);
            self.frontier.stuck.push(bound);
        }

        /// Converts all remaining open nodes into stuck bounds so the level can finish without loss
        /// of bound soundness.
        pub fn abandon(&mut self) {
            let next = self.frontier.next.take().map(approach::Next::into_node);
            let processed = self.take_process().map(|process| process.node().bound());
            let nodes: Vec<node::Node> = next
                .into_iter()
                .chain(self.frontier.queue.drain())
                .collect();
            let bounds: Vec<bound::Bound> = nodes
                .iter()
                .map(|node| {
                    self.metrics.account.leave(node);
                    node.bound()
                })
                .chain(processed)
                .collect();
            self.metrics.account.stick(bounds.len());
            self.frontier.stuck.extend(bounds);
            self.frontier.propagation.reset();
        }

        /// Empties every open, in-process, and stuck node after proving no better point remains.
        pub fn clear(&mut self) {
            self.frontier.next = None;
            self.frontier.sibling = None;
            self.frontier.in_process = None;
            self.frontier.queue.drain().for_each(drop);
            self.frontier.stuck.clear();
            self.frontier.propagation.reset();
            self.metrics.account.emptied();
        }

        // Requeues any active in-process or plunged node and drops sibling/propagation handoffs so
        // rewinding the LP to the root leaves the tree sound for any subsequent search slice.
        pub(crate) fn rewind_to_root(&mut self) {
            if let Some(process) = self.take_process() {
                self.push(process.into_node());
            }
            if let Some(next) = self.frontier.next.take() {
                let node = next.into_node();
                self.metrics.account.leave(&node);
                self.push(node);
            }
            self.frontier.sibling = None;
            self.frontier.propagation.reset();
        }

        /// Returns the tree's current accounted byte usage.
        pub fn bytes(&self) -> memory::Bytes {
            self.metrics.account.bytes()
        }

        /// Recomputes live byte usage across every node held by the tree for invariant tests.
        #[cfg(any(test, feature = "testing"))]
        #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
        pub fn recounted(&self) -> memory::Bytes {
            let nodes = self
                .frontier
                .queue
                .nodes()
                .chain(self.frontier.next.as_ref().map(approach::Next::node))
                .chain(
                    self.frontier
                        .in_process
                        .as_ref()
                        .map(process::Process::node),
                );

            account::Account::counted(nodes, self.frontier.stuck.len())
        }

        /// Checks that every live node's recorded depth matches its encoded branching path length.
        #[cfg(any(test, feature = "testing"))]
        #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
        pub fn derived(&self) -> bool {
            self.frontier
                .queue
                .nodes()
                .chain(self.frontier.next.as_ref().map(approach::Next::node))
                .chain(
                    self.frontier
                        .in_process
                        .as_ref()
                        .map(process::Process::node),
                )
                .all(|node| u32::try_from(node.path().branchings()) == Ok(node.depth()))
        }

        /// Checks that the queue's tracked least bound agrees with a full scan of queued nodes.
        #[cfg(any(test, feature = "testing"))]
        #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
        pub fn scanned(&self) -> bool {
            self.frontier.queue.least() == self.frontier.queue.nodes().map(node::Node::bound).min()
        }

        /// Returns whether no open, in-process, or stuck nodes remain.
        pub fn exhausted(&self) -> bool {
            self.stalled() && self.frontier.stuck.is_empty()
        }

        /// Returns whether no open or in-process nodes remain to process.
        pub fn stalled(&self) -> bool {
            self.frontier.queue.len() == 0
                && self.frontier.next.is_none()
                && self.frontier.in_process.is_none()
        }

        /// Returns the least bound among queued, plunge-next, and in-process nodes.
        pub fn least(&self) -> Option<bound::Bound> {
            let next = self.frontier.next.as_ref().map(|next| next.node().bound());
            let processed = self
                .frontier
                .in_process
                .as_ref()
                .map(|process| process.node().bound());

            self.frontier
                .queue
                .least()
                .into_iter()
                .chain(next)
                .chain(processed)
                .min()
        }

        const MIN_RINS_GRID_STEPS: i128 = 2;
        const MIN_RINS_REL_DEN: u128 = 200;

        /// Returns whether no incumbent exists or `value` remains meaningfully wide above the tree
        /// floor (strictly more than 2 grid steps when a grid is defined and more than 0.5% relative
        /// gap).
        pub fn wide(&self, current: bound::Bound, value: Option<i128>, grid: Option<i128>) -> bool {
            let floor = self
                .least()
                .into_iter()
                .chain(self.frontier.stuck.iter().copied())
                .chain([current])
                .min()
                .and_then(bound::Bound::known)
                .and_then(value::Value::integral);

            match (value, floor) {
                (Some(value), Some(floor)) => {
                    let gap = value.saturating_sub(floor);
                    if gap <= 0 {
                        return false;
                    }
                    if let Some(grid) = grid
                        && gap <= grid.max(1).saturating_mul(Self::MIN_RINS_GRID_STEPS)
                    {
                        return false;
                    }
                    let scale = value.unsigned_abs().max(floor.unsigned_abs()).max(1);

                    u128::try_from(gap)
                        .unwrap_or(0)
                        .saturating_mul(Self::MIN_RINS_REL_DEN)
                        > scale
                }
                _ => true,
            }
        }

        /// Returns whether no incumbent exists or `value` remains strictly above the tree floor.
        pub fn has_gap(&self, current: bound::Bound, value: Option<value::Value>) -> bool {
            let floor = self
                .least()
                .into_iter()
                .chain(self.frontier.stuck.iter().copied())
                .chain([current])
                .min()
                .and_then(bound::Bound::known);
            match (value, floor) {
                (Some(value), Some(floor)) => value > floor,
                _ => true,
            }
        }

        /// Returns whether `value` lies strictly above the tree floor within 5% relative gap.
        pub fn tight_gap(&self, current: bound::Bound, value: Option<value::Value>) -> bool {
            let floor = self
                .least()
                .into_iter()
                .chain(self.frontier.stuck.iter().copied())
                .chain([current])
                .min()
                .and_then(bound::Bound::known);
            let (Some(value), Some(floor)) = (value, floor) else {
                return false;
            };
            if value <= floor {
                return false;
            }
            let v = value.approximate();
            let b = floor.approximate();
            let scale = v.abs().max(b.abs()).max(1.0);
            (v - b) <= 0.05 * scale
        }

        /// Returns whether `gate` admits per-node cutting planes at `current` bound and incumbent `value`.
        pub fn admits_node_cuts(
            &self,
            current: bound::Bound,
            value: Option<value::Value>,
            gate: crate::tree::settings::NodeCutGate,
        ) -> bool {
            match gate {
                crate::tree::settings::NodeCutGate::Always => true,
                crate::tree::settings::NodeCutGate::GapOrRootStall { max_gap } => {
                    self.cuts.root_cut_progress == super::RootCutProgress::Stalled
                        || self.within_gap(current, value, max_gap)
                }
            }
        }

        fn within_gap(
            &self,
            current: bound::Bound,
            value: Option<value::Value>,
            max_gap: ratio::Ratio,
        ) -> bool {
            let Some(value) = value else {
                return true;
            };
            let floor = self
                .least()
                .into_iter()
                .chain(self.frontier.stuck.iter().copied())
                .chain([current])
                .min()
                .and_then(bound::Bound::known);
            let Some(floor) = floor else {
                return false;
            };
            let v = value.approximate();
            let b = floor.approximate();
            let scale = v.abs().max(b.abs()).max(1.0);
            let limit = f64::from(max_gap.numerator()) / f64::from(max_gap.denominator().get());
            (v - b) <= limit * scale
        }

        /// Returns the proven lower bound across every open, in-process, and stuck node.
        pub fn bound(&self) -> Option<proof::Proven> {
            let known = self
                .least()
                .into_iter()
                .chain(self.frontier.stuck.iter().copied())
                .map(bound::Bound::known)
                .collect::<Option<Vec<value::Value>>>()?;

            proof::Proven::least(known.into_iter().map(proof::Proven::Bound))
        }

        // Whether a snapshot the tree's nodes start from keeps its weights: as the setting says,
        // below the soft budget only (at every count where that budget is not a set one), never, or
        // not after the switch where records shed them then.
        pub(crate) fn weights(&self) -> milp_simplex::basis::Weights {
            let above = self.metrics.account.bytes() > self.spec.soft;
            let switched = self.frontier.queue.order() == queue::Order::Newest
                && self.spec.memory.shedding == tree_memory::Shedding::Switched;
            let dropped = match self.spec.memory.warm {
                tree_memory::WarmPart::Never => true,
                tree_memory::WarmPart::BelowSoft => above && self.spec.bounded,
                tree_memory::WarmPart::Kept | tree_memory::WarmPart::Unstored => false,
            };

            match dropped || switched {
                true => milp_simplex::basis::Weights::Drop,
                false => milp_simplex::basis::Weights::Keep,
            }
        }

        // The order the tree takes its open nodes in: best bound until it turned depth-first.
        pub(crate) fn order(&self) -> queue::Order {
            self.frontier.queue.order()
        }

        // Past the soft budget, a tree whose switch is on turns depth-first, its store re-keyed newest
        // first and its bound kept apart; with the switch back on, it returns to best bound once its
        // bytes fall below half the budget. The switch's point for the frame and the trace: the nodes
        // so far, the bytes, the open records and the least bound.
        pub(crate) fn switch(&mut self, nodes: u64) -> Option<memory::Switched> {
            let bytes = self.metrics.account.bytes();
            let order = self.frontier.queue.order();
            match (self.spec.memory.switch, order) {
                (tree_memory::Switch::Off, _) => None,
                (tree_memory::Switch::OneWay | tree_memory::Switch::Back, queue::Order::Best)
                    if bytes > self.spec.soft =>
                {
                    self.frontier.queue.rekey(queue::Order::Newest);
                    let switched = memory::Switched {
                        nodes,
                        bytes: bytes.get(),
                        records: u64::try_from(self.frontier.queue.len()).unwrap_or(u64::MAX),
                        bound: self
                            .least()
                            .and_then(bound::Bound::known)
                            .and_then(value::Value::integral),
                    };
                    self.metrics.account.switched(switched);
                    tracing::debug!(
                        nodes,
                        bytes = bytes.get(),
                        records = switched.records,
                        bound = ?switched.bound,
                        "switched"
                    );
                    Some(switched)
                }
                (tree_memory::Switch::Back, queue::Order::Newest)
                    if bytes.get() < self.spec.soft.get() / 2 =>
                {
                    self.frontier.queue.rekey(queue::Order::Best);
                    tracing::debug!(nodes, bytes = bytes.get(), "switched back");
                    None
                }
                _ => None,
            }
        }

        // The store's steps past best-bound order since the last call, for the work count.
        pub(crate) fn take_steps(&mut self) -> u64 {
            self.frontier.queue.take_steps()
        }

        // The queue's map entries and the children's path entries counted since the last call.
        pub(crate) fn take_handled(&mut self) -> (u64, u64) {
            (
                self.frontier.queue.take_keyed(),
                std::mem::take(&mut self.frontier.copied),
            )
        }

        // Reports the tree's bytes to the job's memory frame before a node is taken, with whether an
        // incumbent is held, and whether the frame now holds more than its hard budget; never with no
        // job.
        pub(crate) fn pressed(
            &mut self,
            job: Option<&job::Job>,
            held: Option<value::Value>,
            memory: tree_memory::TreeMemory,
        ) -> bool {
            let plunges = self.metrics.plunging.plunges();
            let hard = job.and_then(|job| job.frame().hard());
            self.spec.memory = memory;
            self.spec.soft = memory.soft_budget(hard);
            self.spec.bounded = memory.soft_bytes.is_some() || hard.is_some();

            self.metrics.account.report(job, held, plunges)
        }

        fn taken(&mut self) -> Option<approach::Next> {
            if let Some(next) = self.frontier.next.take() {
                self.metrics.account.leave(next.node());
                self.frontier.propagation.take_plunge();
                return Some(next);
            }
            let node = self.frontier.queue.pop()?;
            self.metrics.account.leave(&node);
            let approach = match self.frontier.sibling.take() {
                Some(sibling) if sibling.key() == node.key() => {
                    self.frontier.propagation.take_sibling();
                    sibling.approach()
                }
                Some(sibling) => {
                    self.frontier.sibling = Some(sibling);
                    self.frontier.propagation.clear_arriving();
                    approach::Approach::Jump
                }
                None => {
                    self.frontier.propagation.clear_arriving();
                    approach::Approach::Jump
                }
            };

            Some(approach::Next::new(node, approach))
        }
    }

    // A tree that ends tells the trace the most bytes it held, their parts then and its plunges; only
    // measurement reads it.
    impl Drop for super::Tree {
        fn drop(&mut self) {
            let (peak, shape) = self.metrics.account.peak();
            let plunges = self.metrics.plunging.plunges();
            tracing::debug!(
                peak = peak.get(),
                records = shape.records,
                header = shape.header,
                narrow = shape.narrow,
                wide = shape.wide,
                links = shape.links,
                statuses = shape.statuses,
                weights = shape.weights,
                narrow_entries = shape.narrow_entries,
                wide_entries = shape.wide_entries,
                stuck = shape.stuck,
                depth = shape.depth,
                held = shape.held,
                plunges = plunges.count,
                plunged = plunges.nodes,
                longest = plunges.longest,
                unheld = plunges.unheld,
                "tree memory"
            );
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use milp_core::control::work;
        use milp_core::cut::local;
        use milp_core::lp::{self, chunk, formulation};
        use milp_core::model::{level, value};
        use milp_core::space::node;
        use milp_core::testing::mixed;

        use crate::node::{bound, footprint};
        use crate::tree;
        use crate::tree::settings::tree_memory;

        // A tree on a drawn problem whose count is just past the budget of a tree alone, the soft
        // budget read from `memory` as the solve's entry reads it with no job.
        fn past_alone(memory: tree_memory::TreeMemory) -> milp_simplex::basis::Weights {
            let problem = Arc::new(mixed::Mixed::draw(7).problem().unwrap());
            let lp = lp::NodeLp::new(formulation::Formulation::new(problem).unwrap());
            let level = level::Id::new(0);
            let mut tree = tree::Tree::new(tree::Init {
                level,
                position: level::Position::Last,
                root: lp.mark(),
                bound: bound::Bound::Unknown,
                chunk: chunk::Chunk::new(&lp, work::Weights::default()),
                epoch: node::NodeId::epoch_of(level, 0),
                separators: None,
                local: local::Local::default(),
            });
            let alone = tree_memory::TreeMemory::SOFT_ALONE.get();
            let stuck = usize::try_from(alone / footprint::Footprint::STUCK + 1).unwrap();
            tree.metrics.account.stick(stuck);
            assert!(tree.bytes() > tree_memory::TreeMemory::SOFT_ALONE);
            assert!(!tree.pressed(None, None, memory));

            tree.weights()
        }

        #[test]
        fn a_tree_past_the_budget_of_a_tree_alone_keeps_its_weights_unless_its_soft_budget_is_set()
        {
            let standing = tree_memory::TreeMemory::default();
            assert_eq!(standing.warm, tree_memory::WarmPart::BelowSoft);
            assert_eq!(standing.hard, None);
            assert_eq!(standing.soft_bytes, None);
            assert_eq!(past_alone(standing), milp_simplex::basis::Weights::Keep);

            let set = tree_memory::TreeMemory {
                soft_bytes: Some(tree_memory::TreeMemory::SOFT_ALONE),
                ..standing
            };
            assert_eq!(past_alone(set), milp_simplex::basis::Weights::Drop);

            let kept = tree_memory::TreeMemory {
                warm: tree_memory::WarmPart::Kept,
                ..set
            };
            assert_eq!(past_alone(kept), milp_simplex::basis::Weights::Keep);
        }

        #[test]
        fn wide_gates_rins_by_grid_steps_and_relative_gap() {
            let problem = Arc::new(mixed::Mixed::draw(7).problem().unwrap());
            let lp = lp::NodeLp::new(formulation::Formulation::new(problem).unwrap());
            let level = level::Id::new(0);
            let mut empty_tree = tree::Tree::new(tree::Init {
                level,
                position: level::Position::Last,
                root: lp.mark(),
                bound: bound::Bound::Unknown,
                chunk: chunk::Chunk::new(&lp, work::Weights::default()),
                epoch: node::NodeId::epoch_of(level, 0),
                separators: None,
                local: local::Local::default(),
            });
            let _ = empty_tree.take(None);
            let at = |bound: i128| bound::Bound::At(value::Value::from(bound));

            // No incumbent or unknown bound stays wide.
            assert!(empty_tree.wide(at(100), None, Some(1)));
            assert!(empty_tree.wide(bound::Bound::Unknown, Some(100), Some(1)));
            // 1 or 2 grid steps => false; 3 grid steps (> 0.5%) => true.
            assert!(!empty_tree.wide(at(100), Some(100), Some(1)));
            assert!(!empty_tree.wide(at(100), Some(101), Some(1)));
            assert!(!empty_tree.wide(at(100), Some(102), Some(1)));
            assert!(empty_tree.wide(at(100), Some(103), Some(1)));
            // Large-magnitude tiny relative gap (0.05%) => false; 0.65% => true.
            assert!(!empty_tree.wide(at(99_950), Some(100_000), Some(1)));
            assert!(empty_tree.wide(at(55_000), Some(55_360), Some(1)));
            // Negative objectives & i128 boundaries without overflow.
            assert!(!empty_tree.wide(at(-1_000), Some(-996), Some(1)));
            assert!(empty_tree.wide(at(-1_000), Some(-990), Some(1)));
            assert!(empty_tree.wide(at(i128::MIN / 4), Some(i128::MAX / 4), Some(1)));

            // `has_gap` remains open for any positive primal-dual gap even below `wide`'s 0.5% / 2-step cutoff.
            let v = |n: i128| Some(value::Value::from(n));
            assert!(!empty_tree.has_gap(at(100), v(100)));
            assert!(empty_tree.has_gap(at(100), v(101)));
            assert!(empty_tree.has_gap(at(99_950), v(100_000)));
            assert!(empty_tree.has_gap(at(-1_000), v(-999)));
            assert!(empty_tree.has_gap(bound::Bound::Unknown, v(100)));
            assert!(empty_tree.has_gap(at(100), None));
        }

        // The queue's own entries count apart from its steps: the root put in and drained by an abandon
        // are two, and they steer nothing, so the steps a best-bound queue counts stay at none.
        #[test]
        fn the_queue_s_entries_count_apart_from_its_steps() {
            let problem = Arc::new(mixed::Mixed::draw(7).problem().unwrap());
            let lp = lp::NodeLp::new(formulation::Formulation::new(problem).unwrap());
            let level = level::Id::new(0);
            let mut tree = tree::Tree::new(tree::Init {
                level,
                position: level::Position::Last,
                root: lp.mark(),
                bound: bound::Bound::Unknown,
                chunk: chunk::Chunk::new(&lp, work::Weights::default()),
                epoch: node::NodeId::epoch_of(level, 0),
                separators: None,
                local: local::Local::default(),
            });
            assert_eq!(tree.open(), 1);
            tree.abandon();

            assert_eq!(tree.open(), 0);
            assert_eq!(tree.take_handled(), (2, 0));
            assert_eq!(tree.take_handled(), (0, 0));
            assert_eq!(tree.take_steps(), 0);
        }

        mod due_tests {
            use milp_core::control::work;
            use milp_core::model::{ratio, value};
            use milp_core::space::point;

            use crate::heur::allowance;
            use crate::tree::settings;
            use crate::tree::settings::tree as setting;
            use crate::tree::{self, DuePolicy, RinsCadence, RinsGate};

            fn rins(period: u32, min_nodes: u32, wait: u32) -> setting::Tree {
                setting::Tree::Rins {
                    period: settings::Nodes::new(period),
                    min_nodes: settings::Nodes::new(min_nodes),
                    wait: settings::Nodes::new(wait),
                    allowance: allowance::Allowance {
                        share: ratio::Ratio::new(1, 10).unwrap(),
                        offset: work::Units::new(0),
                        boost: ratio::Ratio::ZERO,
                        boost_cap: ratio::Ratio::ZERO,
                        mult: 1,
                        least: work::Units::new(0),
                        most: work::Units::new(0),
                    },
                }
            }

            fn point() -> point::Relaxed {
                point::Relaxed::new(Vec::new())
            }

            // The nodes, of `count` read from the component's count `from` on with the incumbent's value at
            // each as `value` gives it, at which the gate lent, each taken at once.
            fn lent(
                settings: setting::Tree,
                from: u64,
                count: u64,
                value: impl Fn(u64) -> Option<i128>,
                lends: impl Fn(u64) -> tree::Lends,
            ) -> Vec<u64> {
                let mut due = tree::Due::default();
                (from..from + count)
                    .filter(|node| {
                        due.read(
                            settings,
                            *node,
                            value(*node).map(value::Value::from),
                            lends(*node),
                            DuePolicy {
                                cadence: RinsCadence::Standard,
                                gate: RinsGate::Standard,
                            },
                            point,
                        );
                        due.take().is_some()
                    })
                    .collect()
            }

            fn always(_: u64) -> tree::Lends {
                tree::Lends::Yes
            }

            // Off, nothing is lent; on, a level's tree lends first once it has counted the least nodes and
            // waited since its incumbent, then every period after the node it last lent at.
            #[test]
            fn the_gate_lends_after_the_least_nodes_and_the_wait_then_every_period() {
                let held = |_| Some(10);
                assert!(lent(setting::Tree::Off, 0, 100, held, always).is_empty());
                assert_eq!(lent(rins(10, 25, 0), 5, 60, held, always), [30, 40, 50, 60]);
                assert_eq!(lent(rins(10, 0, 40), 5, 60, held, always), [45, 55]);
                assert_eq!(lent(rins(0, 0, 0), 0, 30, held, always), [0]);
            }

            // A level with no incumbent lends nothing, and a new incumbent starts the wait again.
            #[test]
            fn a_new_incumbent_starts_the_wait_again() {
                let none = |_| None;
                assert!(lent(rins(1, 0, 0), 0, 50, none, always).is_empty());
                let improved = |node| Some(if node < 30 { 10 } else { 9 });
                assert_eq!(
                    lent(rins(5, 0, 20), 0, 60, improved, always),
                    [20, 25, 50, 55]
                );
            }

            // A node that may not lend still counts, and still sees the incumbent change.
            #[test]
            fn a_node_that_may_not_lend_still_counts() {
                let held = |_| Some(10);
                let odd = |node: u64| match node % 2 {
                    1 => tree::Lends::Yes,
                    _ => tree::Lends::No,
                };
                assert_eq!(lent(rins(4, 10, 0), 0, 20, held, odd), [11, 15, 19]);
            }

            // Tight-gap mode halves the RINS lending period (clamped to at least 1).
            #[test]
            fn tight_gap_halves_rins_lending_period() {
                let mut due = tree::Due::default();
                let settings = rins(10, 0, 0);
                let hits: Vec<u64> = (0..20)
                    .filter(|&node| {
                        due.read(
                            settings,
                            node,
                            Some(value::Value::from(10)),
                            tree::Lends::Yes,
                            DuePolicy {
                                cadence: RinsCadence::TightGap,
                                gate: RinsGate::Standard,
                            },
                            point,
                        );
                        due.take().is_some()
                    })
                    .collect();
                assert_eq!(hits, [0, 5, 10, 15]);
            }
        }
    }
}

/// Branch-and-bound search tree for a single lexicographic objective level.
///
/// Maintains the root mark and reduced costs, the open-node frontier (priority queue, active
/// plunge target, held sibling, in-process node, and stuck bounds), node cut separation state
/// and learned bound clauses, and deterministic work/memory metrics.
#[derive(Debug)]
pub struct Tree {
    spec: TreeSpec,
    frontier: Frontier,
    cuts: CutState,
    metrics: TreeMetrics,
}

/// Initialization parameters for constructing a [`Tree`].
#[derive(Debug)]
pub struct Init {
    /// Lexicographic level identifier.
    pub level: level::Id,
    /// Whether earlier levels or the final tie-breaking level is active.
    pub position: level::Position,
    /// Trail mark at the root node's starting state.
    pub root: lp::Mark,
    /// Initial proven bound for the root node.
    pub bound: bound::Bound,
    /// Chunk sizing state inherited from the root LP solve.
    pub chunk: chunk::Chunk,
    /// Epoch tag stamped onto all node ids in this tree.
    pub epoch: u32,
    /// Root cut-loop separators, if the root cut loop ran.
    pub separators: Option<Box<separation::Separators>>,
    /// Per-level local cut store.
    pub local: local::Local,
}

/// Node-counted gate state for lending a node LP optimum to neighbourhood search.
#[derive(Debug, Default)]
pub struct Due {
    opened: Option<u64>,
    seen: Option<value::Value>,
    changed: u64,
    next: u64,
    rens_next: u64,
    rens_runs: u32,
    lent: Option<point::Relaxed>,
}

/// Whether the current node is eligible to lend its LP optimum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lends {
    /// First pass at a fractional optimum with a wide gap above the tree lower bound.
    Yes,
    /// Not eligible to lend its optimum.
    No,
}

/// Running plunge statistics for measurement and memory-frame telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct Plunging {
    done: memory::Plunges,
    current: u64,
}

/// RINS lending cadence mode for period sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RinsCadence {
    Standard,
    TightGap,
}

/// RINS lending gate policy controlling minimum-node and wait requirements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RinsGate {
    Standard,
    Early,
}

/// Combined RINS lending cadence and early-bypass policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DuePolicy {
    pub(crate) cadence: RinsCadence,
    pub(crate) gate: RinsGate,
}

/// Work spent in node actions that reached node processing, split by probes and node cuts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spent {
    nodes: work::Units,
    probes: work::Units,
    cuts: work::Units,
}

#[derive(Debug)]
struct TreeSpec {
    level: level::Id,
    position: level::Position,
    root: root::Root,
    memory: tree_memory::TreeMemory,
    soft: memory::Bytes,
    bounded: bool,
}

#[derive(Debug)]
struct Frontier {
    queue: queue::Queue,
    next: Option<approach::Next>,
    sibling: Option<approach::Sibling>,
    in_process: Option<process::Process>,
    stuck: Vec<bound::Bound>,
    created: u64,
    copied: u64,
    propagation: propagation::PropagationState,
}

/// Whether the level's root cutting-plane loop strictly improved the dual bound.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RootCutProgress {
    #[default]
    Improved,
    Stalled,
}

#[derive(Debug)]
struct CutState {
    chunk: chunk::Chunk,
    separators: Option<Box<separation::Separators>>,
    local: local::Local,
    purged: Vec<cut::PoolRef>,
    pump: Option<work::Units>,
    clauses: clause::ClauseStore,
    restarts: u16,
    last_restart_node: u64,
    root_epoch: u32,
    pending_conflict_columns: Vec<column::Id>,
    last_inference_count: u64,
    root_cut_progress: RootCutProgress,
}

#[derive(Debug)]
struct TreeMetrics {
    spent: Spent,
    due: Due,
    account: account::Account,
    plunging: Plunging,
    diving: dive_cursor::DiveState,
    effort: effort::EffortController,
    last_incumbent: Option<value::Value>,
    last_dual: Option<value::Value>,
}

impl Tree {
    /// Creates a new search tree seeded with its root node from `init`.
    pub fn new(init: Init) -> Tree {
        let root_node = node::Node::root(init.bound, init.epoch);
        let mut account = account::Account::default();
        account.enter(&root_node);
        let mut queue = queue::Queue::default();
        queue.push(root_node);

        Tree {
            spec: TreeSpec {
                level: init.level,
                position: init.position,
                root: root::Root::new(init.root),
                memory: tree_memory::TreeMemory::default(),
                soft: tree_memory::TreeMemory::SOFT_ALONE,
                bounded: false,
            },
            frontier: Frontier {
                queue,
                next: None,
                sibling: None,
                in_process: None,
                stuck: Vec::new(),
                created: 1,
                copied: 0,
                propagation: propagation::PropagationState::default(),
            },
            cuts: CutState {
                chunk: init.chunk,
                separators: init.separators,
                local: init.local,
                purged: Vec::new(),
                pump: None,
                clauses: clause::ClauseStore::default(),
                restarts: 0,
                last_restart_node: 0,
                root_epoch: init.epoch,
                pending_conflict_columns: Vec::new(),
                last_inference_count: 0,
                root_cut_progress: RootCutProgress::Improved,
            },
            metrics: TreeMetrics {
                spent: Spent::default(),
                due: Due::default(),
                account,
                plunging: Plunging::default(),
                diving: dive_cursor::DiveState::default(),
                effort: effort::EffortController::default(),
                last_incumbent: None,
                last_dual: init.bound.known(),
            },
        }
    }

    /// Returns the level's node cut-loop separators, or `None` when no root cut loop ran.
    pub fn separators(&self) -> Option<&separation::Separators> {
        self.cuts.separators.as_deref()
    }

    /// Updates separator row indices after held-out problem rows are loaded into the engine.
    pub fn loaded(&mut self, loaded: &[(row::Id, engine_row::Id)]) {
        self.cuts.separators = self
            .cuts
            .separators
            .take()
            .map(|separators| Box::new(separators.loaded(loaded)));
    }

    /// Returns the per-level local cut store.
    pub fn local(&self) -> &local::Local {
        &self.cuts.local
    }

    /// Returns a mutable reference to the per-level local cut store.
    pub fn local_mut(&mut self) -> &mut local::Local {
        &mut self.cuts.local
    }

    /// Returns mutable references to the local cut store and chunk sizer for a node cut loop.
    pub fn cutting(&mut self) -> (&mut local::Local, &mut chunk::Chunk) {
        (&mut self.cuts.local, &mut self.cuts.chunk)
    }

    /// Queues pool references purged by a node cut loop for the next node batch.
    pub fn purged(&mut self, list: Vec<cut::PoolRef>) {
        self.cuts.purged.extend(list);
    }

    /// Takes and clears the pending pool purge list.
    pub fn take_purged(&mut self) -> Vec<cut::PoolRef> {
        std::mem::take(&mut self.cuts.purged)
    }

    /// Returns the work breakdown spent in node actions so far.
    pub fn spent(&self) -> Spent {
        self.metrics.spent
    }

    /// Returns the level identifier this tree solves.
    pub fn level(&self) -> level::Id {
        self.spec.level
    }

    /// Returns whether this tree solves an earlier or the final level.
    pub fn position(&self) -> level::Position {
        self.spec.position
    }

    /// Returns whether an incumbent of `value` rules out a node with `bound`.
    ///
    /// Strictly worse bounds are always dominated; equal bounds are dominated on earlier
    /// levels where tie-breaking does not apply.
    pub fn dominated(&self, bound: bound::Bound, value: Option<value::Value>) -> bool {
        match (bound.known(), value, self.spec.position) {
            (Some(bound), Some(value), _) if bound > value => true,
            (Some(bound), Some(value), level::Position::Earlier) => bound == value,
            _ => false,
        }
    }

    /// Returns whether only tie-breaking order can distinguish a node of `bound` from `value`.
    pub fn contested(&self, bound: bound::Bound, value: Option<value::Value>) -> bool {
        self.spec.position == level::Position::Last && value.is_some() && bound.known() == value
    }

    /// Returns a mutable reference to the tree's node LP chunk sizer.
    pub fn chunk_mut(&mut self) -> &mut chunk::Chunk {
        &mut self.cuts.chunk
    }

    /// Stores the active node process until the next action resumes it.
    pub fn hold_process(&mut self, process: process::Process) {
        self.metrics.account.enter(process.node());
        self.frontier.in_process = Some(process);
    }

    /// Takes the active node process out of the tree for the next action.
    pub fn take_process(&mut self) -> Option<process::Process> {
        let process = self.frontier.in_process.take()?;
        self.metrics.account.leave(process.node());

        Some(process)
    }

    /// Returns the currently held node process, if any.
    #[cfg(feature = "testing")]
    #[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
    pub fn in_process(&self) -> Option<&process::Process> {
        self.frontier.in_process.as_ref()
    }

    /// Returns the root state (trail mark, reduced costs, optimum point, and basis).
    pub fn root(&self) -> &root::Root {
        &self.spec.root
    }

    /// Stores the root optimum's reduced costs for subsequent incumbent-driven fixing.
    pub fn keep(&mut self, costs: fixing::ReducedCost) {
        self.spec.root.keep(costs);
    }

    /// Returns whether a node has lent an LP optimum that has not yet been taken.
    pub fn lending(&self) -> bool {
        self.metrics.due.lending()
    }

    /// Takes the lent node LP optimum in problem column order, if one is waiting.
    pub fn take_lent(&mut self) -> Option<point::Relaxed> {
        self.metrics.due.take()
    }

    /// Records the settled root optimum's relaxed point and optional warm-start basis.
    pub fn settled(&mut self, point: point::Relaxed, basis: Option<core_start::Start>) {
        self.spec.root.settled(point, basis);
    }

    /// Advances the root trail mark to incorporate all global `fixings` discovered since the
    /// last reroot, clearing the tree if the tightened boxes become empty.
    ///
    /// Fails with [`invariant::Error`] if a fixing cannot be mapped or the engine rejects undo.
    pub fn reroot(
        &mut self,
        lp: &mut lp::NodeLp,
        fixings: core_fixing::View<'_>,
        space: &impl space::Space,
    ) -> Result<(), invariant::Error> {
        if fixings.len() <= self.spec.root.fixed() {
            return Ok(());
        }
        let decisions =
            path::Decision::fixings(fixings, self.spec.root.fixed(), space, lp.formulation())
                .ok_or_else(|| invariant::Error::new(&"search::tree::reroot"))?;
        lp.undo(self.spec.root.mark())
            .map_err(|error| invariant::Error::engine(&"search::tree::reroot", &error))?;

        match approach::Approach::replay(lp, decisions)? {
            lp::Arrival::Empty => self.clear(),
            lp::Arrival::Ready => self.spec.root.moved(lp.mark(), fixings.len()),
        }
        Ok(())
    }

    /// Derives global bound fixings from the stored root reduced costs at incumbent `value`.
    pub fn derive(
        &mut self,
        formulation: &formulation::Formulation,
        value: value::Value,
    ) -> Vec<change::Change> {
        let Some(cutoff) = formulation
            .objective(self.spec.level)
            .and_then(|objective| objective.cutoff(value, self.spec.position))
        else {
            return Vec::new();
        };

        self.spec.root.fixings(value, cutoff)
    }

    pub(crate) fn clauses(&self) -> &clause::ClauseStore {
        &self.cuts.clauses
    }

    pub(crate) fn clauses_mut(&mut self) -> &mut clause::ClauseStore {
        &mut self.cuts.clauses
    }

    pub(crate) fn queue_conflict_columns(&mut self, columns: &[column::Id]) {
        self.cuts
            .pending_conflict_columns
            .extend_from_slice(columns);
    }

    pub(crate) fn drain_conflict_columns(&mut self) -> Vec<column::Id> {
        std::mem::take(&mut self.cuts.pending_conflict_columns)
    }

    pub(crate) fn set_last_inference(&mut self, count: u64) {
        self.cuts.last_inference_count = count;
    }

    pub(crate) fn take_last_inference(&mut self) -> u64 {
        std::mem::take(&mut self.cuts.last_inference_count)
    }

    pub(crate) fn set_root_cut_progress(&mut self, progress: RootCutProgress) {
        self.cuts.root_cut_progress = progress;
    }

    // Restarts the open frontier back to a fresh root node carrying the global dual bound, global
    // fixings, learned cuts/clauses, and updated pseudocosts when bounded restart triggers fire
    // cleanly without any stuck bounds or active VIPR proof sink.
    pub(crate) fn maybe_restart(
        &mut self,
        lp: &mut lp::NodeLp,
        fixings: core_fixing::View<'_>,
        space: &impl space::Space,
        pseudocosts: &mut pseudocost::Pseudocosts,
        input: RestartInput,
    ) -> Result<bool, invariant::Error> {
        let crate::tree::settings::Restarts::Bounded {
            max_restarts,
            cooldown_nodes,
            min_activity: _,
        } = input.policy
        else {
            return Ok(false);
        };
        let adaptive = matches!(self.metrics.effort.mode(), effort::EffortMode::Adaptive(_));
        let cooldown_met = match adaptive {
            true => self
                .metrics
                .effort
                .heuristic_due(effort::HeuristicKind::Restart),
            false => input.processed >= self.cuts.last_restart_node.saturating_add(cooldown_nodes),
        };
        if !self.frontier.stuck.is_empty()
            || self.frontier.in_process.is_some()
            || (self.frontier.queue.len() == 0 && self.frontier.next.is_none())
            || self.cuts.restarts >= max_restarts
            || !cooldown_met
        {
            return Ok(false);
        }
        let new_fixings =
            u64::try_from(fixings.len().saturating_sub(self.spec.root.fixed())).unwrap_or(u64::MAX);
        // Only restart when newly learned global fixings strictly tighten the root domain.
        if new_fixings == 0 {
            return Ok(false);
        }
        let Some(next_restarts) = self.cuts.restarts.checked_add(1) else {
            return Ok(false);
        };
        let Some(floor) = self.least() else {
            return Ok(false);
        };

        lp.undo(self.spec.root.mark())
            .map_err(|error| invariant::Error::engine(&"search::tree::restart", &error))?;
        self.reroot(lp, fixings, space)?;
        if self.frontier.queue.len() == 0 && self.frontier.next.is_none() {
            return Ok(false);
        }

        self.frontier.next = None;
        self.frontier.sibling = None;
        self.frontier.queue.drain().for_each(drop);
        self.frontier.propagation.reset();
        self.frontier.created = 1;
        self.metrics.account.emptied();
        self.cuts.root_epoch = space::node::NodeId::epoch_of(self.spec.level, next_restarts);
        let root_node = node::Node::root(floor, self.cuts.root_epoch);
        self.metrics.account.enter(&root_node);
        self.frontier.queue.push(root_node);
        self.cuts.restarts = next_restarts;
        self.cuts.last_restart_node = input.processed;
        self.metrics.effort.record_heuristic_work(
            effort::HeuristicKind::Restart,
            effort::HeurOutcome::GapImproved,
            work::Units::new(0),
        );
        pseudocosts.clear_restart_updates();
        tracing::debug!(
            restarts = self.cuts.restarts,
            nodes = input.processed,
            "restart"
        );

        Ok(true)
    }

    // The level's root owes the pump its turn, the root LP having taken `solved`.
    pub(crate) fn owe(&mut self, solved: work::Units) {
        self.cuts.pump = Some(solved);
    }

    // The root LP's work where the pump's turn is still owed, taken once.
    pub(crate) fn take_pump(&mut self) -> Option<work::Units> {
        self.cuts.pump.take()
    }

    pub(crate) fn init_effort(&mut self, mode: effort::EffortMode, root_lp: work::Units) {
        let mut controller = effort::EffortController::from_mode(mode);
        controller.record_root_lp(root_lp);
        self.metrics.effort = controller;
    }

    pub(crate) fn effort(&self) -> &effort::EffortController {
        &self.metrics.effort
    }

    pub(crate) fn effort_mut(&mut self) -> &mut effort::EffortController {
        &mut self.metrics.effort
    }

    pub(crate) fn node_lp(&mut self, units: work::Units) {
        self.metrics.effort.record_tree_lp(units);
    }

    pub(crate) fn observe_progress(&mut self, incumbent: Option<value::Value>) {
        let incumbent_improved = match (self.metrics.last_incumbent, incumbent) {
            (None, Some(_)) => true,
            (Some(old), Some(new)) => new < old,
            _ => false,
        };
        if incumbent_improved {
            self.metrics.last_incumbent = incumbent;
            self.metrics
                .effort
                .record_progress(effort::ProgressSignal::Incumbent);
        }
        if let Some(proof::Proven::Bound(dual)) = self.bound() {
            let moved = match (self.metrics.last_dual, incumbent) {
                (None, _) => true,
                (Some(old), Some(inc)) => {
                    let old_f = old.approximate();
                    let new_f = dual.approximate();
                    let inc_f = inc.approximate();
                    let gap = (inc_f - old_f).max(0.0);
                    gap > 0.0 && (new_f - old_f) >= gap / 4.0
                }
                (Some(old), None) => {
                    let old_f = old.approximate();
                    let new_f = dual.approximate();
                    (new_f - old_f) >= old_f.abs().max(1.0) / 4.0
                }
            };
            if moved {
                self.metrics.last_dual = Some(dual);
                self.metrics
                    .effort
                    .record_progress(effort::ProgressSignal::DualGap);
            }
        }
    }

    pub(crate) fn acted(&mut self, units: work::Units) {
        self.metrics.spent = self.metrics.spent.acted(units);
    }

    pub(crate) fn probed(&mut self, units: work::Units) {
        self.metrics.spent = self.metrics.spent.probed(units);
        self.metrics.effort.record_sb(units);
    }

    pub(crate) fn cut(&mut self, units: work::Units) {
        self.metrics.spent = self.metrics.spent.cut(units);
        self.metrics.effort.record_cuts(units);
    }

    // Reads a node for the neighbourhood search beside the tree, lending its optimum where the
    // setting's gate opens (`Due::read`).
    pub(crate) fn due(
        &mut self,
        settings: setting::Tree,
        nodes: u64,
        value: Option<value::Value>,
        lends: Lends,
        policy: DuePolicy,
        point: impl FnOnce() -> point::Relaxed,
    ) {
        if matches!(self.metrics.effort.mode(), effort::EffortMode::Adaptive(_)) {
            if let setting::Tree::Rins { allowance, .. } = settings
                && value.is_some()
                && lends == Lends::Yes
                && self
                    .metrics
                    .effort
                    .heuristic_due(effort::HeuristicKind::Rins)
            {
                self.metrics.due.lend_adaptive(point());
                self.metrics.effort.record_heuristic_work(
                    effort::HeuristicKind::Rins,
                    effort::HeurOutcome::NoProgress,
                    allowance.least.max(work::Units::new(131_072)),
                );
            }
            return;
        }
        self.metrics
            .due
            .read(settings, nodes, value, lends, policy, point);
    }

    pub(crate) fn due_rens(
        &mut self,
        settings: setting::TreeRens,
        nodes: u64,
        lends: Lends,
        point: impl FnOnce() -> point::Relaxed,
    ) {
        if matches!(self.metrics.effort.mode(), effort::EffortMode::Adaptive(_)) {
            if let setting::TreeRens::Periodic { max_runs, .. } = settings
                && lends == Lends::Yes
                && self.metrics.due.rens_runs() < max_runs
                && self
                    .metrics
                    .effort
                    .heuristic_due(effort::HeuristicKind::TreeRens)
            {
                self.metrics.due.lend_rens_adaptive(point());
                self.metrics.effort.record_heuristic_work(
                    effort::HeuristicKind::TreeRens,
                    effort::HeurOutcome::NoProgress,
                    work::Units::new(0),
                );
            }
            return;
        }
        self.metrics.due.read_rens(settings, nodes, lends, point);
    }

    pub(crate) fn nodes_processed(&self) -> u64 {
        self.metrics.plunging.plunges().nodes
    }

    pub(crate) fn has_in_process(&self) -> bool {
        self.frontier.in_process.is_some()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RestartInput {
    pub(crate) policy: crate::tree::settings::Restarts,
    pub(crate) processed: u64,
}

pub mod approach {
    //! Node arrival routes, next-node handoffs, and held sibling states.
    //!
    //! # References
    //!
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use milp_core::invariant;
    use milp_core::lp;
    use milp_core::space::record;
    use milp_simplex::hot;

    use crate::node::{self, bound, path};

    /// How the node LP moves to a branch-and-bound node.
    ///
    /// A jump undoes to the level's root and replays the node's path; a plunge starts from the
    /// parent's optimum and applies the node's own decisions; a sibling undoes to the parent's mark
    /// and resumes its hot-start hold without refactorisation, falling back to a jump if the hold went
    /// stale.
    #[derive(Clone, Copy, Debug)]
    pub enum Approach {
        /// Undo to the level root, replay the full path, and load the parent's basis snapshot.
        Jump,
        /// Continue directly from the parent's active LP state by applying only the node's own bounds.
        Plunge,
        /// Undo to the parent's mark and resume the parent's held hot-start state.
        Sibling {
            /// Trail mark recorded at the parent's optimum.
            parent: lp::Mark,
            /// Engine hot-start handle captured at the parent's optimum.
            hold: hot::Hold,
        },
    }

    impl Approach {
        /// Moves `lp` to `node` from `root` and returns the arrival route and feasibility status.
        ///
        /// Returns an invariant error if undoing to `root` or tightening a path decision fails inside
        /// the LP engine.
        pub fn arrive(
            self,
            lp: &mut lp::NodeLp,
            root: lp::Mark,
            node: &node::Node,
        ) -> Result<(record::Route, lp::Arrival), invariant::Error> {
            let (route, decisions) = match self {
                Approach::Jump => (record::Route::Jump, Approach::jump(lp, root, node)?),
                Approach::Plunge => (record::Route::Plunge, node.own()),
                // Both fail only when the engine moved on since the hold: a jump elsewhere undid the
                // parent's mark, or probing overwrote the hold.
                Approach::Sibling { parent, hold } => {
                    let resumed = lp.undo(parent).is_ok() && lp.resume(&hold, node.basis()).is_ok();
                    match resumed {
                        true => (record::Route::Resume, node.own()),
                        false => (record::Route::Fallback, Approach::jump(lp, root, node)?),
                    }
                }
            };

            Ok((route, Approach::replay(lp, decisions)?))
        }

        // The decisions in order, each on the trail with its reason and depth; the engine sees the
        // same bounds in the same order as one call over them all.
        pub(crate) fn replay(
            lp: &mut lp::NodeLp,
            decisions: impl IntoIterator<Item = path::Decision>,
        ) -> Result<lp::Arrival, invariant::Error> {
            for decision in decisions {
                let arrival =
                    lp.tighten(&[decision.change()], decision.reason(), decision.depth())?;
                if arrival == lp::Arrival::Empty {
                    return Ok(arrival);
                }
            }

            Ok(lp::Arrival::Ready)
        }

        fn jump<'n>(
            lp: &mut lp::NodeLp,
            root: lp::Mark,
            node: &'n node::Node,
        ) -> Result<path::Decisions<'n>, invariant::Error> {
            lp.undo(root)
                .map_err(|error| invariant::Error::engine(&"search::approach::jump", &error))?;

            Ok(node.path().decisions())
        }
    }

    /// The next node selected for processing paired with its [`Approach`].
    #[derive(Clone, Debug)]
    pub struct Next {
        node: node::Node,
        approach: Approach,
    }

    impl Next {
        /// Pairs a selected `node` with how the LP will arrive at it.
        pub fn new(node: node::Node, approach: Approach) -> Next {
            Next { node, approach }
        }

        /// The selected node.
        pub fn node(&self) -> &node::Node {
            &self.node
        }

        /// How the LP moves to this node.
        pub fn approach(&self) -> Approach {
            self.approach
        }

        /// Consumes this handoff and returns the node.
        pub fn into_node(self) -> node::Node {
            self.node
        }
    }

    /// The open sibling of a plunged child, retaining its parent's mark and hot-start hold.
    #[derive(Clone, Copy, Debug)]
    pub struct Sibling {
        key: (bound::Bound, u64),
        parent: lp::Mark,
        hold: hot::Hold,
    }

    impl Sibling {
        /// Records an open sibling identified by `key` together with its parent's trail mark and hold.
        pub fn new(key: (bound::Bound, u64), parent: lp::Mark, hold: hot::Hold) -> Sibling {
            Sibling { key, parent, hold }
        }

        /// The `(bound, sequence)` key that identifies this sibling in the open-node queue.
        pub fn key(&self) -> (bound::Bound, u64) {
            self.key
        }

        /// Builds the [`Approach::Sibling`] route for resuming this sibling from its parent state.
        pub fn approach(&self) -> Approach {
            Approach::Sibling {
                parent: self.parent,
                hold: self.hold,
            }
        }
    }
}

pub(crate) mod closing {
    //! Unified node-closing observer dispatching to shadow measurement and conflict learning.

    use milp_core::certificate::derivation;
    use milp_core::cut;
    use milp_core::cut::{conflict as cut_conflict, pool};
    use milp_core::lp::{self, domain, propagation, trail};
    use milp_core::model::level;
    use milp_core::space::{hold, node, record};
    use milp_simplex::{bound, certificate};

    use crate::conflict;
    use crate::tree::shadow;

    /// Combines optional off-path [`shadow::Shadow`] measurement and active [`conflict::Analyzer`]
    /// learning so every node-closing site passes each proof once while the LP engine still holds it.
    #[derive(Debug)]
    pub struct Closing {
        shadow: Option<shadow::Shadow>,
        analyzer: Option<conflict::Analyzer>,
    }

    impl Closing {
        /// Wraps optional `shadow` and `analyzer` observers, returning `None` when both are absent.
        pub fn new(
            shadow: Option<shadow::Shadow>,
            analyzer: Option<conflict::Analyzer>,
        ) -> Option<Box<Closing>> {
            (shadow.is_some() || analyzer.is_some()).then(|| Box::new(Closing { shadow, analyzer }))
        }

        /// Notifies observers that held problem rows were loaded into the engine.
        pub fn loaded(&mut self, loaded: &[(milp_core::model::row::Id, milp_simplex::row::Id)]) {
            if let Some(shadow) = &mut self.shadow {
                shadow.loaded(loaded);
            }
        }

        /// Dispatches an LP infeasibility or cutoff proof to the analyzer (when enabled for `site`)
        /// and shadow observer while the engine still holds the proof state.
        pub fn proved(
            &mut self,
            lp: &lp::NodeLp,
            site: record::Site,
            depth: u32,
            proof: Option<(
                certificate::Binding,
                Vec<(milp_simplex::row::Id, bound::Multiplier)>,
            )>,
            cutoff: Option<(milp_simplex::objective::Id, i64)>,
        ) {
            let analyzer = self
                .analyzer
                .as_mut()
                .filter(|analyzer| analyzer.settings().children.reads(site));
            match (&mut self.shadow, analyzer) {
                (Some(shadow), Some(analyzer)) => {
                    analyzer.proved_site(lp, site, proof.clone(), cutoff);
                    shadow.proved(lp, site, depth, proof, cutoff);
                }
                (Some(shadow), None) => shadow.proved(lp, site, depth, proof, cutoff),
                (None, Some(analyzer)) => analyzer.proved_site(lp, site, proof, cutoff),
                (None, None) => {}
            }
        }

        /// Reports a propagation-emptied node box to the shadow observer.
        pub fn emptied(
            &self,
            lp: &lp::NodeLp,
            depth: u32,
            source: propagation::Emptied,
            start: &domain::Domain,
        ) {
            if let Some(shadow) = &self.shadow {
                shadow.emptied(lp, depth, source, start);
            }
        }

        /// Evaluates shadowed learned rows against a node's post-propagation `domain`.
        pub fn visit(
            &self,
            lp: &lp::NodeLp,
            domain: &domain::Domain,
            lineage: &node::Lineage,
            depth: u32,
        ) {
            if let Some(shadow) = &self.shadow {
                shadow.visit(lp, domain, lineage, depth);
            }
        }

        /// Mutable access to the active [`conflict::Analyzer`], if conflict learning is enabled.
        pub fn analyzer(&mut self) -> Option<&mut conflict::Analyzer> {
            self.analyzer.as_mut()
        }

        /// Commits buffered learned conflict rows into `pool` without evicting live trail reasons.
        ///
        /// When `only` is `Some(level)`, rows that do not hold at `level` are discarded. When the
        /// analyzer is stating derivations for a proof writer, returns each accepted conflict
        /// reference paired with its optional derivation.
        pub fn commit(
            &mut self,
            lp: &lp::NodeLp,
            pool: &mut pool::CutPool,
            held: &[hold::Hold],
            only: Option<level::Id>,
        ) -> Vec<(cut::ConflictRef, Option<derivation::Derivation>)> {
            let Some(analyzer) = &mut self.analyzer else {
                return Vec::new();
            };
            #[cfg(not(feature = "testing"))]
            let _ = held;
            let caps = analyzer.settings().caps;
            let learned: Vec<cut_conflict::Learned> = analyzer
                .take()
                .into_iter()
                .filter(|learned| {
                    only.is_none_or(|level| {
                        learned
                            .proof()
                            .validity()
                            .is_some_and(|validity| validity.reach().holds_at(level))
                    })
                })
                .collect();
            if learned.is_empty() {
                return Vec::new();
            }
            let live: Vec<cut::ConflictRef> = lp
                .trail()
                .entries()
                .iter()
                .filter_map(|entry| match entry.reason() {
                    trail::Reason::Pool(record) => record.conflict(),
                    _ => None,
                })
                .collect();
            let model = lp.engine().model();
            let shape = cut_conflict::Shape::new(
                u64::from(model.rows()),
                u64::from(model.columns()),
                model.nonzeros(),
            );
            let stated = match analyzer.stating() {
                conflict::Stating::Stated => pool.stated_learn(learned, &caps, shape, &live),
                conflict::Stating::Unstated => {
                    pool.learn(learned, &caps, shape, &live);
                    Vec::new()
                }
            };
            #[cfg(feature = "testing")]
            milp_core::cut::record::Record::place(&lp.formulation().shared(), held);

            stated
        }
    }
}

pub mod constants {
    //! Immutable solve-wide configuration carried by [`crate::tree::Search`].

    use milp_core::control::{net, work};
    use milp_core::cut::{families, gomory};
    use milp_core::model::level;

    use crate::tree::{context, holdout, settings};

    /// Fixed parameters for a branch-and-bound solve.
    ///
    /// Carries the active cut families, Gomory and cut-loop settings, search settings, deterministic
    /// work weights, pacing grain, and wall-clock safety net.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Constants {
        families: families::Families,
        gomory: gomory::settings::Settings,
        cuts: milp_core::cut::settings::Settings,
        settings: settings::Settings,
        weights: work::Weights,
        grain: work::Grain,
        net: net::SafetyNet,
    }

    impl Constants {
        /// Builds immutable solve constants from cut, search, work, pacing, and safety-net settings.
        pub fn new(
            families: families::Families,
            gomory: gomory::settings::Settings,
            cuts: milp_core::cut::settings::Settings,
            settings: settings::Settings,
            weights: work::Weights,
            grain: work::Grain,
            net: net::SafetyNet,
        ) -> Constants {
            Constants {
                families,
                gomory,
                cuts,
                settings,
                weights,
                grain,
                net,
            }
        }

        /// Deterministic work weights applied to LP, cut, and propagation counts.
        pub fn weights(&self) -> work::Weights {
            self.weights
        }

        /// Active cut-separator family bitmask.
        pub fn families(&self) -> families::Families {
            self.families
        }

        /// Gomory mixed-integer cut settings.
        pub fn gomory(&self) -> gomory::settings::Settings {
            self.gomory
        }

        /// Root and node cut-loop settings.
        pub fn cuts(&self) -> milp_core::cut::settings::Settings {
            self.cuts
        }

        /// Wall-clock safety net consulted at cooperative stop points.
        pub fn net(&self) -> net::SafetyNet {
            self.net
        }

        /// Search tuning settings.
        pub fn settings(&self) -> settings::Settings {
            self.settings
        }

        /// Pacing grain for chunk sizing and cooperative checks.
        pub fn grain(&self) -> work::Grain {
            self.grain
        }

        /// Pairs these constants with a borrowed caller `domain` to build a [`context::Context`].
        pub fn context<'a, A>(&self, domain: &'a A) -> context::Context<'a, A> {
            context::Context::new(domain, *self)
        }

        // The constants a level the search begins runs with: these, or, where the settings hold the
        // root LP's raise rule, chunk bound and held-out rows' gate and hold to the first level, these
        // with those four at their defaults.
        pub(crate) fn at(&self, level: level::Id, begun: &crate::tree::Begun) -> Constants {
            match self.settings.level.first.later(level, begun) {
                false => *self,
                true => self.later(),
            }
        }

        fn later(&self) -> Constants {
            let defaults = settings::Settings::default();

            Constants {
                settings: settings::Settings {
                    lp: settings::Lp {
                        raise: defaults.lp.raise,
                        bound: defaults.lp.bound,
                        holdout: holdout::Settings {
                            gate: defaults.lp.holdout.gate,
                            hold: defaults.lp.holdout.hold,
                            ..self.settings.lp.holdout
                        },
                        ..self.settings.lp
                    },
                    ..self.settings
                },
                ..*self
            }
        }
    }
}

pub mod context {
    //! Borrowed read-only context passed throughout search execution.

    use milp_core::control::{net, work};
    use milp_core::cut::families;

    use crate::tree::{constants, settings};

    /// Read-only context pairing the caller domain seams with the active level's [`constants::Constants`].
    #[derive(Debug)]
    pub struct Context<'c, A> {
        domain: &'c A,
        constants: constants::Constants,
    }

    impl<A> Clone for Context<'_, A> {
        fn clone(&self) -> Self {
            *self
        }
    }

    impl<A> Copy for Context<'_, A> {}

    impl<'c, A> Context<'c, A> {
        /// Pairs a borrowed caller `domain` with immutable solve `constants`.
        pub fn new(domain: &'c A, constants: constants::Constants) -> Context<'c, A> {
            Context { domain, constants }
        }

        /// The borrowed caller domain implementing [`crate::tree::lowered::Lowered`].
        pub fn domain(&self) -> &'c A {
            self.domain
        }

        /// Active cut-separator family bitmask.
        pub fn families(&self) -> families::Families {
            self.constants.families()
        }

        /// Builds the cutting-plane context consumed by root and node cut loops.
        pub fn cuts(&self) -> milp_core::cut::context::Context {
            milp_core::cut::context::Context::new(
                self.constants.families(),
                self.constants.gomory(),
                self.constants.cuts(),
                self.constants.weights(),
                self.constants.grain(),
                self.constants.net(),
            )
        }

        /// Search tuning settings for the active level.
        pub fn settings(&self) -> settings::Settings {
            self.constants.settings()
        }

        /// Deterministic work weights.
        pub fn weights(&self) -> work::Weights {
            self.constants.weights()
        }

        /// Pacing grain for chunk sizing and cooperative checks.
        pub fn grain(&self) -> work::Grain {
            self.constants.grain()
        }

        /// Wall-clock safety net.
        pub fn net(&self) -> net::SafetyNet {
            self.constants.net()
        }
    }
}

pub mod fixing {
    //! Exact reduced-cost fixing for integer columns against an incumbent cutoff.
    //!
    //! # References
    //!
    //! - Harlan Crowder, Ellis L. Johnson, Manfred Padberg (1983). Solving large-scale zero-one linear programming problems. Operations Research 31(5):803-834.
    //! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

    use std::cmp::Ordering;

    use milp_core::invariant;
    use milp_core::lp::{change, column as lp_column, domain, formulation};
    use milp_core::model::column;
    use milp_simplex::{bound, exact, solution};

    /// Exact reduced-cost table captured at an LP optimum for integer columns.
    ///
    /// Moving an integer column off the bound priced by its reduced cost `d_j` increases the exact
    /// LP lower bound by at least `|d_j|` per unit; any step taking the bound past `cutoff` is
    /// pruned exactly.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct ReducedCost {
        bound: exact::Value,
        costs: Vec<Cost>,
    }

    impl ReducedCost {
        // f64 only skips columns whose exact move could not be short of their box; this margin
        // keeps rounding from skipping one that could.
        const MARGIN: f64 = 1e-9;

        /// Captures exact non-zero reduced costs for all unfixed integer columns at an LP optimum.
        ///
        /// Returns an invariant error if reading a safe reduced cost from `view` fails.
        pub fn read(
            view: &solution::View<'_>,
            safe: &bound::Safe,
            formulation: &formulation::Formulation,
            domain: &domain::Domain,
        ) -> Result<ReducedCost, invariant::Error> {
            let at = |_| invariant::Error::new(&"search::fixing::read");
            let free = domain.free();
            let costs = formulation
                .map()
                .columns()
                .filter(|(_, integrality)| *integrality == column::Integrality::Integer)
                .filter_map(|(id, _)| {
                    let interval = domain.of(id).filter(|_| !domain.settled(id))?;
                    Some((id, interval, domain.sides(id)?))
                })
                .map(|(id, interval, (lower, upper))| {
                    let reduced = view.safe_reduced_cost(id.column()).map_err(at)?;
                    // A move is counted from the side the reduced cost prices, which must bound the
                    // column; one that only steers gives the bound no such term.
                    let anchored = |reduced: &exact::Value| match reduced.sign() {
                        Ordering::Greater => !free || lower.finite().is_some(),
                        Ordering::Less => !free || upper.finite().is_some(),
                        Ordering::Equal => false,
                    };
                    Ok(reduced
                        .map(|reduced| reduced.value())
                        .filter(anchored)
                        .map(|reduced| Cost::new(id, reduced, interval)))
                })
                .filter_map(Result::transpose)
                .collect::<Result<Vec<_>, invariant::Error>>()?;

            Ok(ReducedCost {
                bound: safe.value(),
                costs,
            })
        }

        /// Number of stored reduced-cost entries scanned by [`ReducedCost::fixings`] at `cutoff`, or
        /// `0` when no positive gap remains.
        pub fn walked(&self, cutoff: i64) -> u64 {
            match self.gap(cutoff) {
                Some(_) => self.costs.len() as u64,
                None => 0,
            }
        }

        /// Computes exact bound tightenings valid for all solutions with objective at most `cutoff`,
        /// updating stored intervals so subsequent calls emit only strictly tighter bounds.
        pub fn fixings(&mut self, cutoff: i64) -> Vec<change::Change> {
            let Some(gap) = self.gap(cutoff) else {
                return Vec::new();
            };
            let bound = self.bound;
            let (costs, changes): (Vec<Cost>, Vec<Option<change::Change>>) = self
                .costs
                .iter()
                .map(|cost| match ReducedCost::fix(&bound, cost, gap, cutoff) {
                    Some((interval, change)) => (cost.narrowed(interval), Some(change)),
                    None => (cost.clone(), None),
                })
                .unzip();

            self.costs = costs;
            changes.into_iter().flatten().collect()
        }

        // The cutoff's distance above the costs' bound, none where it is not a number or negative.
        fn gap(&self, cutoff: i64) -> Option<f64> {
            let gap = cutoff as f64 - self.bound.approximate();

            (!gap.is_nan() && gap >= 0.0).then_some(gap)
        }

        fn fix(
            bound: &exact::Value,
            cost: &Cost,
            gap: f64,
            cutoff: i64,
        ) -> Option<(domain::Interval, change::Change)> {
            let interval = cost.interval();
            let width = interval.upper().checked_sub(interval.lower())?;
            if width <= 0 {
                return None;
            }
            let (step, side) = match cost.reduced().sign() {
                Ordering::Greater => (*cost.reduced(), bound::Side::Upper),
                Ordering::Less => (cost.reduced().negated()?, bound::Side::Lower),
                Ordering::Equal => return None,
            };
            let estimate = gap / step.approximate();
            if estimate.is_nan() || estimate >= width as f64 * (1.0 + ReducedCost::MARGIN) + 1.0 {
                return None;
            }

            let steps = i64::try_from(bound.steps_within(&step, cutoff)?).ok()?;
            if steps >= width {
                return None;
            }
            Some(match side {
                bound::Side::Upper => {
                    let upper = interval.lower() + steps;
                    (
                        domain::Interval::new(interval.lower(), upper),
                        change::Change::new(cost.column(), side, upper),
                    )
                }
                bound::Side::Lower => {
                    let lower = interval.upper() - steps;
                    (
                        domain::Interval::new(lower, interval.upper()),
                        change::Change::new(cost.column(), side, lower),
                    )
                }
            })
        }
    }

    /// One integer column's exact reduced cost at an LP optimum together with its current active box.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Cost {
        column: lp_column::Id,
        reduced: exact::Value,
        interval: domain::Interval,
    }

    impl Cost {
        /// Creates a reduced-cost entry for `column` with exact `reduced` cost and active `interval`.
        pub fn new(
            column: lp_column::Id,
            reduced: exact::Value,
            interval: domain::Interval,
        ) -> Cost {
            Cost {
                column,
                reduced,
                interval,
            }
        }

        /// The node LP column identifier.
        pub fn column(&self) -> lp_column::Id {
            self.column
        }

        /// Exact reduced cost at the captured optimum.
        pub fn reduced(&self) -> &exact::Value {
            &self.reduced
        }

        /// Current column interval narrowed by all fixings already emitted from this entry.
        pub fn interval(&self) -> domain::Interval {
            self.interval
        }

        /// Returns a copy of this entry narrowed to `interval`.
        pub fn narrowed(&self, interval: domain::Interval) -> Cost {
            Cost {
                interval,
                ..self.clone()
            }
        }
    }
}

pub mod lowered {
    //! Combined domain-seam trait required by the branch-and-bound search.

    use milp_core::cut::base;
    use milp_core::space::{self, acceptor, hold};

    /// The four seams a lowered problem exposes to the search: solution acceptance and ranking,
    /// held-level bound lowering, custom cut bases, and column-space mapping.
    pub trait Lowered:
        acceptor::Acceptor + hold::HoldLowering + base::BaseSource + space::Space
    {
    }

    impl<T> Lowered for T where
        T: acceptor::Acceptor + hold::HoldLowering + base::BaseSource + space::Space
    {
    }
}
