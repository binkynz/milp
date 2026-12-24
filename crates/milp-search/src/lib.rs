//! Unified Node 0 through parallel branch-and-bound and lexicographic hold orchestration.
//!
//! Coordinates pure-LP dispatch, pre-LP primal racing (`before_lp`), parallel root tasks and
//! cutting-plane loops (`par_root`, `root_cuts`), barrier-synchronous worker epochs (`epoch`,
//! `barrier`, `commit`), deterministic restarts (`restart`), optimal-face tie resolution
//! (`tie_passes`), persistent lexicographic working formulations (`holds`, `levels`), and
//! parent-space progress events for decomposed levels (`level_events`).

use milp_core::{clock, exec, problem, space, util};
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::policy;

pub(crate) mod branch;

mod barrier;
mod before_lp;
mod bigint_math;
mod clock_merge;
mod commit;
mod coordinator;
pub(crate) mod cut_apply;
mod cut_carry;
mod driver;
mod epoch;
mod holds;
mod holds_apply;
mod level_events;
mod levels;
mod merged_runs;
mod node_tasks;
mod outcome;
mod par_root;
mod pure_lp;
mod recession;
mod request;
mod restart;
mod root;
mod root_cuts;
mod root_tasks;
mod sub_presolve;
mod sub_solve;
mod tie_passes;
mod vipr_bridge;
mod warm;
mod waves;
mod worker_budget;

pub use self::branch::BranchError;
pub use self::outcome::{
    DriverStage, EpochTaskKind, HoldState, LevelOutcome, NullObserver, RootTaskRole, SearchError,
    SearchEvent, SearchObserver, SolveOutcome, SolveStatus, SolveWitnesses, ViprStatus,
};
pub use holds::LexLevelCoordinator;
pub use request::SearchRequest;
pub use sub_solve::SearchSubSolveRunner;

/// Search stage, work phase, and cumulative solve work at which an incumbent was verified.
///
/// Pure telemetry: values are copied from counters the search already maintains and are never
/// read by any algorithmic decision, so recording them cannot perturb the search path.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Discovery {
    /// Lifecycle stage that produced the incumbent.
    pub stage: heur::ExecutionStage,
    /// Work phase charged while the incumbent was produced.
    pub phase: metrics::Phase,
    /// Cumulative deterministic solve sub-ticks (all levels, passes, and restarts) at discovery.
    pub cumulative_sub_ticks: u64,
}

impl Discovery {
    /// Builds a discovery stamp from its stage, phase, and cumulative solve sub-ticks.
    #[must_use]
    pub const fn new(
        stage: heur::ExecutionStage,
        phase: metrics::Phase,
        cumulative_sub_ticks: u64,
    ) -> Self {
        Self {
            stage,
            phase,
            cumulative_sub_ticks,
        }
    }

    /// Returns a copy re-attributed to [`metrics::Phase::SubMip`] when `rule` is an LNS rule.
    #[must_use]
    pub fn refined_for_rule(self, rule: Option<heur::RuleFamily>) -> Self {
        match rule.map(heur::RuleFamily::lns_class) {
            Some(heur::LnsClass::Lns) => Self {
                phase: metrics::Phase::SubMip,
                ..self
            },
            Some(heur::LnsClass::Standard) | None => self,
        }
    }

    /// Stable search-stage label: `pre_lp`, `root_lp`, `root_cuts`, `root_heuristics`, `tree`,
    /// or `sub_mip` (root phases outside these report their [`metrics::Phase::name`]).
    #[must_use]
    pub const fn stage_label(self) -> &'static str {
        match (self.stage, self.phase) {
            (heur::ExecutionStage::PreLp, _) => "pre_lp",
            (heur::ExecutionStage::Polish, _) | (_, metrics::Phase::SubMip) => "sub_mip",
            (heur::ExecutionStage::Tree, _) => "tree",
            (heur::ExecutionStage::Root, phase) => phase.name(),
        }
    }
}

/// Path-neutral attribution of one verified incumbent: provenance, generating rule, and the
/// stage and deterministic work at which it was found.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IncumbentAttribution {
    /// Provenance category (integral node LP, heuristic, warm start/carry, or caller).
    pub origin: space::lazy::Source,
    /// Candidate source family reported by the producing heuristic.
    pub source: heur::CandidateSource,
    /// Producing heuristic rule family, when originating from a named rule.
    pub rule: Option<heur::RuleFamily>,
    /// Search stage, work phase, and cumulative solve work at discovery.
    pub discovery: Discovery,
    /// Search node sequence at which the incumbent was verified.
    pub found_at_node: u64,
}

impl IncumbentAttribution {
    /// Stable source label: `node_lp`, `start`, `caller`, the producing rule name (for example
    /// `feasibility_jump` or `dive_guided`), or the candidate source name when no rule is set.
    #[must_use]
    pub fn source_label(&self) -> &'static str {
        match self.origin {
            space::lazy::Source::Node => "node_lp",
            space::lazy::Source::Start => "start",
            space::lazy::Source::Caller => "caller",
            space::lazy::Source::Heuristic => self
                .rule
                .map_or_else(|| self.source.name(), heur::RuleFamily::name),
        }
    }

    /// Cumulative deterministic solve work units (`1` work unit = `1,024` sub-ticks) at discovery.
    #[must_use]
    pub const fn work_units(&self) -> u64 {
        clock::DetClock::sub_ticks_to_work_units(self.discovery.cumulative_sub_ticks)
    }

    /// Returns whichever attribution was found first (smaller cumulative work, then node;
    /// ties keep `self`).
    #[must_use]
    pub const fn earlier(self, other: Self) -> Self {
        let a = (self.discovery.cumulative_sub_ticks, self.found_at_node);
        let b = (other.discovery.cumulative_sub_ticks, other.found_at_node);
        if b.0 < a.0 || (b.0 == a.0 && b.1 < a.1) {
            other
        } else {
            self
        }
    }

    /// Returns whichever attribution was found last (larger cumulative work, then node;
    /// ties keep `self`).
    #[must_use]
    pub const fn later(self, other: Self) -> Self {
        let a = (self.discovery.cumulative_sub_ticks, self.found_at_node);
        let b = (other.discovery.cumulative_sub_ticks, other.found_at_node);
        if b.0 > a.0 || (b.0 == a.0 && b.1 > a.1) {
            other
        } else {
            self
        }
    }
}

/// First and final incumbent attribution recorded for one level or a whole solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct IncumbentTrail {
    /// Attribution of the first verified incumbent, if any was found.
    pub first: Option<IncumbentAttribution>,
    /// Attribution of the final (best) verified incumbent, if any was found.
    pub last: Option<IncumbentAttribution>,
}

/// Verified incumbent point paired with deterministic search discovery metadata.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncumbentRecord {
    /// Full verified candidate solution, objective, and source.
    pub point: heur::PrimalCandidate,
    /// Search node sequence at which this incumbent was verified.
    pub found_at_node: u64,
    /// Deterministic sub-tick timestamp within the active level when verified.
    pub found_work_sub_ticks: u64,
    /// Exact rational values across all problem objective levels.
    pub rank_objectives: Vec<number::Rational>,
    /// Boxed telemetry lineage (never read by search decisions); boxed to keep records compact.
    lineage: Box<Lineage>,
}

/// Own and lineage-first attribution carried by an [`IncumbentRecord`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lineage {
    found: IncumbentAttribution,
    first_found: IncumbentAttribution,
}

impl IncumbentRecord {
    /// Builds a record whose attribution lineage starts at itself.
    #[must_use]
    pub fn new(
        point: heur::PrimalCandidate,
        found_at_node: u64,
        found_work_sub_ticks: u64,
        rank_objectives: Vec<number::Rational>,
        origin: space::lazy::Source,
        discovery: Discovery,
    ) -> Self {
        let found = IncumbentAttribution {
            origin,
            source: point.source,
            rule: point.rule,
            discovery,
            found_at_node,
        };
        Self {
            point,
            found_at_node,
            found_work_sub_ticks,
            rank_objectives,
            lineage: Box::new(Lineage {
                found,
                first_found: found,
            }),
        }
    }

    /// Attribution of how this point itself was found (telemetry only).
    #[must_use]
    pub fn found(&self) -> IncumbentAttribution {
        self.lineage.found
    }

    /// Attribution of the first incumbent in the lineage this record superseded (telemetry only).
    #[must_use]
    pub fn first_found(&self) -> IncumbentAttribution {
        self.lineage.first_found
    }

    /// Returns this record with its lineage extended by `prev` (the incumbent it supersedes or is
    /// merged with), keeping the earliest first-found attribution. `O(1)` telemetry bookkeeping.
    #[must_use]
    pub fn succeeding(mut self, prev: Option<&Self>) -> Self {
        if let Some(p) = prev {
            self.lineage.first_found = p.lineage.first_found.earlier(self.lineage.first_found);
        }
        self
    }

    /// Copies the telemetry attribution (own and lineage) of `origin_rec` onto this record, used
    /// when a record is rebuilt from the same point (projection, re-verification, reassembly).
    #[must_use]
    pub fn with_attribution_of(mut self, origin_rec: &Self) -> Self {
        *self.lineage = *origin_rec.lineage;
        self
    }

    /// Overrides both lineage ends (used when one record is assembled from several lineages).
    #[must_use]
    pub(crate) fn with_lineage(
        mut self,
        first_found: IncumbentAttribution,
        found: IncumbentAttribution,
    ) -> Self {
        *self.lineage = Lineage { found, first_found };
        self
    }

    /// Restarts the attribution lineage at this record (used when a new lexicographic level
    /// begins, so the carried point becomes that level's first incumbent).
    #[must_use]
    pub fn with_fresh_lineage(mut self) -> Self {
        self.lineage.first_found = self.lineage.found;
        self
    }
}

/// Reports `bound`, capped at `incumbent`, as a [`SearchEvent::DualBoundImproved`] on `level`.
/// Incumbent-based reductions make a restricted bound valid only below the incumbent.
pub(crate) fn report_dual_bound(
    observer: &mut dyn SearchObserver,
    level: problem::objective::LevelId,
    bound: Option<&number::Rational>,
    incumbent: Option<&number::Rational>,
    cumulative_sub_ticks: u64,
) {
    let Some(bound) = bound else {
        return;
    };
    let capped = match incumbent {
        Some(inc) if inc < bound => inc,
        _ => bound,
    };
    observer.on_event(&SearchEvent::DualBoundImproved {
        level,
        bound: capped.clone(),
        cumulative_sub_ticks,
    });
}

/// Stores `rec` into `best`, extending the attribution lineage of the incumbent it replaces.
pub(crate) fn adopt_incumbent(best: &mut Option<IncumbentRecord>, rec: IncumbentRecord) {
    let rec = rec.succeeding(best.as_ref());
    *best = Some(rec);
}

/// Execution interface implemented by the exact Node 0 + B&C + Lex solve driver.
pub trait SolveDriver {
    /// Solves `request` deterministically to optimality, proof of infeasibility/unboundedness,
    /// or earliest anytime stop reason while emitting coarse [`SearchEvent`]s to `observer`.
    fn solve(
        &mut self,
        request: SearchRequest<'_>,
        observer: &mut dyn SearchObserver,
    ) -> Result<SolveOutcome, SearchError>;
}

/// Concrete exact deterministic search driver implementing [`SolveDriver`].
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelSearchDriver;

impl KernelSearchDriver {
    /// Creates a new [`KernelSearchDriver`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl SolveDriver for KernelSearchDriver {
    fn solve(
        &mut self,
        request: SearchRequest<'_>,
        observer: &mut dyn SearchObserver,
    ) -> Result<SolveOutcome, SearchError> {
        driver::run_solve_driver(request, observer)
    }
}

/// Persistent lexicographic hold and working-clone coordinator across problem levels.
pub trait LevelCoordinator {
    /// Active objective level currently targeted for solving.
    fn active_level(&self) -> problem::objective::LevelId;

    /// Current hold enforcement state attached to `level`.
    fn hold_state(&self, level: problem::objective::LevelId) -> HoldState;

    /// Transitions level state across levels respecting [`policy::LexHoldPolicy`].
    fn advance_level(
        &mut self,
        outcome: LevelOutcome,
        policy: &policy::LexHoldPolicy,
    ) -> Result<(), SearchError>;
}

/// Computes the cumulative deterministic stop ceiling in sub-ticks combining global
/// `execution.work_limit` and per-level `search.budgets.level_work_limit`.
pub(crate) fn effective_cumulative_limit_sub_ticks(
    mip_policy: &policy::MipPolicy,
    global_clock: &clock::GlobalClock,
) -> Option<u64> {
    let exec_limit = mip_policy
        .execution
        .work_limit
        .map(policy::DetBudget::sub_ticks);
    let level_limit = mip_policy.search.budgets.level_work_limit.map(|budget| {
        global_clock
            .historical_sub_ticks()
            .saturating_add(budget.sub_ticks())
    });

    exec_limit.into_iter().chain(level_limit).min()
}

/// Returns remaining cumulative deterministic work in sub-ticks before hitting either
/// `execution.work_limit` or `search.budgets.level_work_limit`.
pub(crate) fn remaining_work_sub_ticks(
    mip_policy: &policy::MipPolicy,
    global_clock: &clock::GlobalClock,
) -> Option<u64> {
    effective_cumulative_limit_sub_ticks(mip_policy, global_clock)
        .map(|limit| limit.saturating_sub(global_clock.cumulative_sub_ticks()))
}

/// Loads or adapts `basis` onto `lp`, returning `Ok(false)` only for expected model/row
/// mismatches (`BridgeBasisError::is_incompatible`) so callers fall back to a cold start while
/// propagating session state and invariant errors loudly.
pub(crate) fn load_basis_or_cold(
    lp: &mut milp_model::lp_bridge::session::LpSession,
    basis: &milp_model::lp_bridge::basis::BasisState,
) -> Result<bool, milp_model::lp_bridge::session::SessionError> {
    match lp.load_basis_or_adapt(basis) {
        Ok(()) => Ok(true),
        Err(milp_model::lp_bridge::session::SessionError::Basis { error })
            if error.is_incompatible() =>
        {
            Ok(false)
        }
        Err(err) => Err(err),
    }
}

/// Runs `op` under an outer stop frame when `stop_sub_ticks` is `Some`, guaranteeing the frame
/// expires at the remaining budget without altering inner heuristic planning.
pub(crate) fn with_optional_stop_frame<T>(
    clk: &mut clock::DetClock,
    stop_sub_ticks: Option<u64>,
    op: impl FnOnce(&mut clock::DetClock) -> T,
) -> T {
    with_optional_stop_frame_expired(clk, stop_sub_ticks, op).0
}

/// Runs `op` under an outer stop frame when `stop_sub_ticks` is `Some`, returning both the
/// result and whether the frame was expired on exit.
pub(crate) fn with_optional_stop_frame_expired<T>(
    clk: &mut clock::DetClock,
    stop_sub_ticks: Option<u64>,
    op: impl FnOnce(&mut clock::DetClock) -> T,
) -> (T, bool) {
    with_exact_stop_frame(clk, stop_sub_ticks.map(|limit| limit.max(1)), op)
}

/// Like [`with_optional_stop_frame_expired`], but a zero `stop_sub_ticks` is honored as an
/// already expired frame instead of being floored to one sub-tick.
pub(crate) fn with_exact_stop_frame<T>(
    clk: &mut clock::DetClock,
    stop_sub_ticks: Option<u64>,
    op: impl FnOnce(&mut clock::DetClock) -> T,
) -> (T, bool) {
    match stop_sub_ticks {
        Some(limit) => {
            let mut frame = clk.push_stop_frame_sub_ticks(limit);
            let res = op(frame.clock_mut());
            let expired = frame.is_expired();
            let _ = frame.finish();
            (res, expired)
        }
        None => (op(clk), false),
    }
}

/// Returns an epoch identifier no other solve on `execution`'s pool is using.
pub(crate) fn next_solve_id(execution: &exec::Execution) -> exec::SolveId {
    match execution {
        exec::Execution::Pool { pool, .. } => pool.next_solve_id(),
        // Without a shared pool there is nothing to tell apart.
        _ => exec::SolveId::new(0),
    }
}

/// Returns the per-mille share of equality rows among all constraints of `problem`.
pub(crate) fn eq_row_ratio_pm(problem: &problem::Problem) -> u32 {
    let eq = problem
        .constraints()
        .linear()
        .filter(|(_, lin)| {
            let (lo, hi) = lin.bounds();
            lo.is_some() && lo == hi
        })
        .count();

    util::ratio_per_mille(eq, problem.constraints().len())
}

/// Evaluates stop conditions on `global_clock` against both `execution.work_limit` and
/// `search.budgets.level_work_limit` plus cooperative `cancel`.
pub(crate) fn check_budget(
    mip_policy: &policy::MipPolicy,
    global_clock: &clock::GlobalClock,
    cancel: Option<&clock::CancelToken>,
) -> clock::CheckOutcome {
    global_clock.check(
        effective_cumulative_limit_sub_ticks(mip_policy, global_clock),
        cancel,
    )
}

/// Returns `true` if cumulative work across levels has reached `execution.work_limit`.
pub(crate) const fn execution_limit_reached(
    mip_policy: &policy::MipPolicy,
    cumulative_sub_ticks: u64,
) -> bool {
    matches!(mip_policy.execution.work_limit, Some(limit) if cumulative_sub_ticks >= limit.sub_ticks())
}

#[cfg(test)]
mod test_support {
    /// Covering model of `n` binaries under `n / 2` rows of five pseudo-random members, two of
    /// which must be chosen.
    pub(crate) fn cover_problem(n: usize) -> milp_core::problem::Problem {
        use milp_core::{domain, problem};

        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_binary().expect("x")).collect();
        let mut state = 0x9e37_79b9_u64;
        let mut draw = |bound: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695);
            usize::try_from(state >> 33).expect("draw") % bound
        };
        for tag in 0..n / 2 {
            let mut row = std::collections::BTreeSet::new();
            while row.len() < 5 {
                row.extend(cols.get(draw(n)));
            }
            b.add_linear_domain(
                row.into_iter().map(|c| (c, 1)).collect(),
                domain::Range::AtLeast(2),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(tag).expect("tag"),
                )),
            )
            .expect("row");
        }
        let costs = cols
            .iter()
            .map(|&c| (c, 20 + i64::try_from(draw(31)).expect("cost")))
            .collect::<Vec<_>>();
        b.add_level(
            problem::objective::Sense::Minimize,
            costs,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("objective");
        b.build().expect("problem")
    }

    use milp_core::space;
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::metrics;

    pub(crate) fn incumbent(
        point: heur::PrimalCandidate,
        rank_objectives: Vec<number::Rational>,
    ) -> crate::IncumbentRecord {
        crate::IncumbentRecord::new(
            point,
            0,
            0,
            rank_objectives,
            space::lazy::Source::Heuristic,
            crate::Discovery::new(
                heur::ExecutionStage::Tree,
                metrics::Phase::TreeHeuristics,
                0,
            ),
        )
    }
}
