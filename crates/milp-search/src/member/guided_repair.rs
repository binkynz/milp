//! Non-Lagrangian post-member guided weighted-violation repair pass.
//!
//! # References
//!
//! - A. Caprara, M. Fischetti, P. Toth (1999). A heuristic method for the set covering problem. Operations Research 47(5):730-743.
//! - P. Morris (1993). The breakout method for escaping from local minima. In Proc. AAAI-93, AAAI Press, pp. 40-45.
//! - T. Berthold (2006). Primal Heuristics for Mixed Integer Programs. Diploma thesis, Technische Universität Berlin (carried out at Zuse Institute Berlin).
//! - G. Hendel (2022). Adaptive large neighborhood search for mixed integer programming. Mathematical Programming Computation 14(2):185-221.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use milp_core::certificate::proof;
use milp_core::control::{self, job, net, tally, work};
use milp_core::invariant;
use milp_core::lp::domain;
use milp_core::lp::structure::slots;
use milp_core::model::{column, level, problem, ratio, value};
use milp_core::space::method as core_method;
use milp_core::space::shared::Shared as _;
use milp_core::space::{self, acceptor, change, hold, point, record, shared};

use crate::heur::{self, allowance, evaluator, guide, ledger as heur_ledger, repair};
use crate::ledger::{self, kept};
use crate::member;
use crate::portfolio::method;
use crate::state;

/// Whether the non-Lagrangian guided-repair pass runs after a level's members.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Switch {
    /// Guided repair is disabled.
    #[default]
    Off,
    /// Guided repair runs before classic polish passes.
    On,
}

impl Switch {
    /// Returns `true` when guided repair is enabled.
    pub fn is_on(self) -> bool {
        self == Switch::On
    }
}

/// Post-member guided weighted-violation repair pass driven without any Lagrangian dependency.
///
/// Starts from the lowest box with optional scaled LP steering, skips open levels already within
/// a 33% relative gap of a positive proven bound, caps work solely from work spent at the level,
/// its own ledger, and problem size, and skips runs collecting VIPR proofs.
pub struct GuidedRepair<'p, A: acceptor::Acceptor> {
    build: member::Build<'p, A>,
    config: RepairConfig,
    memory: RepairState,
}

impl<'p, A: acceptor::Acceptor + hold::HoldLowering + space::Space> GuidedRepair<'p, A> {
    const READINGS: u64 = 16;
    const OFFSET: u64 = 64_000;
    const OFFSET_GRAINS: u64 = 8;
    const UNHELD_GRAINS: u64 = 32;
    const MOST_GRAINS: u64 = 64;
    const MAX_ZERO_YIELDS: u32 = 3;
    const STEER_SCALE: f64 = 0.04;

    /// Creates a guided-repair pass with prefix-safe allowance scaled by `grain`.
    pub fn new(
        build: member::Build<'p, A>,
        weights: work::Weights,
        grain: work::Units,
        net: net::SafetyNet,
    ) -> GuidedRepair<'p, A> {
        let grain = grain.max(work::Units::new(1));

        GuidedRepair {
            build,
            config: RepairConfig {
                weights,
                grain,
                net,
                allowance: GuidedRepair::<A>::default_allowance(grain),
            },
            memory: RepairState::default(),
        }
    }

    /// Runs guided repair at most once per `(level, held)` when the level is open, uncertified,
    /// unhalted, outside the 33% gap gate, and admitted by the prefix-safe allowance.
    pub fn polish<D>(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        steer: Option<&member::Steer>,
        level_spent: work::Units,
    ) -> Result<work::Units, invariant::Error>
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        if state.domain().collected().is_some()
            || GuidedRepair::<A>::closed(state)
            || self.config.net.fired()
            || GuidedRepair::<A>::halted(state)
        {
            return Ok(work::Units::new(0));
        }

        let key = HoldKey {
            level: state.level().id(),
            held: state.held().to_vec(),
        };
        if self.memory.ran.as_ref() == Some(&key) || GuidedRepair::<A>::within_gap(state) {
            return Ok(work::Units::new(0));
        }
        if self.memory.ledger_key.as_ref() != Some(&key) {
            self.memory.ledger = heur_ledger::Ledger::default();
            self.memory.ledger_key = Some(key.clone());
        }

        let unheld = state.value().is_none();
        let Some(allow_cap) = self.cap(level_spent, unheld) else {
            self.memory.ledger = self.memory.ledger.gated();
            return Ok(work::Units::new(0));
        };
        self.memory.ran = Some(key);

        let guide_kind = match steer {
            Some(_) => "relaxed",
            None => "lowest",
        };
        let span = tracing::info_span!(
            "polish",
            pass = "guided_repair",
            guide = guide_kind,
            work = tracing::field::Empty,
            kept = tracing::field::Empty,
        );
        let (spent, kept) = span.in_scope(|| self.pass(state, steer, allow_cap))?;
        span.record("work", spent.get());
        span.record("kept", kept);

        Ok(spent)
    }

    fn pass<D>(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        steer: Option<&member::Steer>,
        allow_cap: work::Units,
    ) -> Result<(work::Units, bool), invariant::Error>
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        let opened = Instant::now();
        let Some((mip, acceptor, read)) = (self.build)()? else {
            return Ok((work::Units::new(0), false));
        };
        let level = state.level().id();
        let (caps, lowering) = member::Lowered::of(&mip, &acceptor, state, self.config.weights)?;
        let (rows, columns) = (caps.rows, caps.columns);
        let formed = self.config.weights.read(read).add(lowering);
        let mut total_spent = work::Units::new(0);
        if read > 0 || formed.get() > 0 {
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::read(read).add(tally::Tally::charged(formed)),
            );
            state.charge(formed);
            total_spent = total_spent.add(formed);
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(opened.elapsed()),
        );
        if self.config.net.fired() || GuidedRepair::<A>::halted(state) {
            self.memory.ledger = self
                .memory
                .ledger
                .ran(total_spent, heur_ledger::Found::Empty);
            return Ok((total_spent, false));
        }

        let forced: Vec<change::Change> = milp_core::space::shared::Shared::fixings(state)
            .since(0)
            .filter_map(|listed| acceptor.inward(listed))
            .collect();
        let width = mip.columns().len();
        let guide_started = Instant::now();
        let values = GuidedRepair::<A>::steer_values(width, steer);
        let guide = guide::Guide::new(point::Relaxed::new(values), forced, BTreeMap::new());
        let guide_touched = u64::try_from(width).unwrap_or(u64::MAX);
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(guide_started.elapsed()),
        );
        let guide_read = guide_touched;
        let guide_units = self.config.weights.polish(guide_read);
        if guide_read > 0 || guide_units.get() > 0 {
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::polished(guide_read).add(tally::Tally::improved(guide_units)),
            );
            state.charge(guide_units);
            total_spent = total_spent.add(guide_units);
        }
        if self.config.net.fired() || GuidedRepair::<A>::halted(state) {
            self.memory.ledger = self
                .memory
                .ledger
                .ran(total_spent, heur_ledger::Found::Empty);
            return Ok((total_spent, false));
        }

        let nonzeros: usize = mip.rows().iter().map(|(_, row)| row.terms().len()).sum();
        let size_entries = u64::try_from(nonzeros)
            .unwrap_or(u64::MAX)
            .saturating_mul(GuidedRepair::<A>::READINGS)
            .saturating_add(GuidedRepair::<A>::OFFSET);
        let size_cap = self
            .config
            .weights
            .polish(size_entries)
            .max(self.config.grain);
        let cap = allow_cap.max(size_cap);

        let domain = domain::Domain::new(
            mip.columns()
                .iter()
                .map(|(_, column)| {
                    domain::Interval::new(column.bounds().lower(), column.bounds().upper())
                })
                .collect(),
        );
        let slots = slots::Slots::new(None, None, None, None, None);
        let nosub = NoSub;
        let view = heur::View::new(&mip, &domain, None, Some(&guide), None, &slots, &nosub);
        let mut repair = repair::Repair::new(
            Arc::clone(&mip),
            hold::Caps::new(rows, columns),
            level,
            self.config.grain,
            self.config.weights,
        );

        let mut used = work::Units::new(0);
        let mut offered_any = false;
        let mut improved_any = false;
        let mut zero_yields = 0_u32;
        while used < cap {
            let took = Instant::now();
            let mut meter = work::Meter::default();
            let advanced = heur::Heuristic::advance(&mut repair, &view, &mut meter);
            let mut candidates = repair.take();
            let done = match advanced {
                heur::Step::Yield => false,
                heur::Step::Done(mut final_candidates) => {
                    candidates.append(&mut final_candidates);
                    true
                }
                heur::Step::Failed(_) => true,
            };
            if !candidates.is_empty() {
                let mut pace = job::Pace::new(
                    state.job(),
                    control::Point::Polish,
                    work::Grain::new(self.config.grain, self.config.grain),
                );
                pace.meter(meter.tally());
                for candidate in candidates {
                    if let Ok(evaluated) = evaluator::Evaluator.evaluate_paced(
                        candidate,
                        &mip,
                        (&space::Identity, &acceptor),
                        None,
                        (&mut meter, &mut pace),
                    ) && let Some(solution) = evaluated.outward(&acceptor)
                    {
                        offered_any = true;
                        if let Some(before) = state.value() {
                            member::Rival::new(solution, method::Kind::Improvement).offer(state);
                            if state.value().is_some_and(|after| after < before) {
                                improved_any = true;
                            }
                        } else {
                            state.advancing(method::Kind::Improvement);
                            if milp_core::space::shared::Shared::offer(state, solution)
                                == shared::Offered::Improved
                            {
                                improved_any = true;
                            }
                        }
                    }
                }
            }
            milp_core::space::record::Recorder::time(
                state.domain_mut(),
                record::Span::Action(took.elapsed()),
            );
            let step_spent = meter.spent();
            if step_spent.get() > 0 || meter.tally() != tally::Tally::default() {
                milp_core::space::shared::Shared::count(
                    state,
                    meter
                        .tally()
                        .counts()
                        .add(tally::Tally::improved(step_spent)),
                );
                state.charge(step_spent);
                total_spent = total_spent.add(step_spent);
                used = used.add(step_spent);
            }
            let stopped = GuidedRepair::<A>::halted(state);
            if done || GuidedRepair::<A>::closed(state) || self.config.net.fired() || stopped {
                break;
            }
            if step_spent.get() == 0 {
                zero_yields = zero_yields.saturating_add(1);
                if zero_yields >= GuidedRepair::<A>::MAX_ZERO_YIELDS {
                    break;
                }
            } else {
                zero_yields = 0;
            }
        }

        let outcome = match (improved_any, offered_any) {
            (true, _) => heur_ledger::Found::Yes,
            (false, true) => heur_ledger::Found::Refused,
            (false, false) => heur_ledger::Found::Empty,
        };
        self.memory.ledger = self.memory.ledger.ran(total_spent, outcome);

        Ok((total_spent, improved_any))
    }

    fn steer_values(width: usize, steer: Option<&member::Steer>) -> Vec<f64> {
        let Some(steer) = steer else {
            return vec![0.0; width];
        };

        (0..width)
            .map(|slot| {
                let raw = u32::try_from(slot)
                    .ok()
                    .and_then(|id| steer.point().value(column::Id::new(id)));
                match raw {
                    Some(v) if v.is_finite() && v > 0.0 => {
                        v.min(1.0) * GuidedRepair::<A>::STEER_SCALE
                    }
                    _ => 0.0,
                }
            })
            .collect()
    }

    fn within_gap<D: ledger::Hook>(state: &state::MipState<kept::Kept<D>>) -> bool {
        let Some(val) = state.value() else {
            return false;
        };
        let Some(proof::Proven::Bound(bnd)) = state.bound() else {
            return false;
        };
        if bnd <= value::Value::from(0) {
            return false;
        }
        if val <= bnd {
            return true;
        }

        val.saturating_sub(bnd)
            .checked_mul(value::Value::from(3))
            .is_some_and(|gap| gap <= bnd)
    }

    fn default_allowance(grain: work::Units) -> allowance::Allowance {
        let scaled = |mult: u64| work::Units::new(grain.get().saturating_mul(mult));

        allowance::Allowance {
            share: ratio::Ratio::new(1, 4).unwrap_or(ratio::Ratio::ZERO),
            offset: scaled(GuidedRepair::<A>::OFFSET_GRAINS),
            boost: ratio::Ratio::new(1, 2).unwrap_or(ratio::Ratio::ZERO),
            boost_cap: ratio::Ratio::new(1, 1).unwrap_or(ratio::Ratio::ZERO),
            mult: 1,
            least: grain,
            most: scaled(GuidedRepair::<A>::MOST_GRAINS),
        }
    }

    fn cap(&self, level_spent: work::Units, unheld: bool) -> Option<work::Units> {
        let allow = self.config.allowance.cap(&self.memory.ledger, level_spent);
        if unheld {
            let floor = work::Units::new(
                self.config
                    .grain
                    .get()
                    .saturating_mul(GuidedRepair::<A>::UNHELD_GRAINS),
            );
            return Some(
                allow
                    .unwrap_or(floor)
                    .max(floor)
                    .min(self.config.allowance.most),
            );
        }

        allow
    }

    fn halted<D: ledger::Hook>(state: &state::MipState<kept::Kept<D>>) -> bool {
        state
            .job()
            .is_some_and(|job| job.at(control::Point::Polish) != job::Verdict::Go)
    }

    fn closed<D: ledger::Hook>(state: &state::MipState<kept::Kept<D>>) -> bool {
        !milp_core::space::shared::Shared::open(state)
    }
}

#[derive(Clone, Copy, Debug)]
struct RepairConfig {
    weights: work::Weights,
    grain: work::Units,
    net: net::SafetyNet,
    allowance: allowance::Allowance,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HoldKey {
    level: level::Id,
    held: Vec<hold::Hold>,
}

#[derive(Default)]
struct RepairState {
    ledger_key: Option<HoldKey>,
    ledger: heur_ledger::Ledger,
    ran: Option<HoldKey>,
}

struct NoSub;

impl core_method::SubSolve for NoSub {
    fn solve(
        &self,
        _problem: &problem::MipProblem,
        _budget: work::Units,
        _meter: &mut work::Meter,
    ) -> core_method::SubSolveOutcome {
        core_method::SubSolveOutcome::Unsolved
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use milp_core::certificate::proof;
    use milp_core::control::{job, memory, net, work};
    use milp_core::invariant;
    use milp_core::model::{builder, column, level, problem, row, value};
    use milp_core::space::{self, acceptor, hold, point, solution};
    use milp_core::testing::{covering, lexicographic};
    use milp_simplex::{column as engine_column, row as engine_row};

    use crate::ledger::{self, kept};
    use crate::lex::levels;
    use crate::member::{self, guided_repair};
    use crate::portfolio::method;
    use crate::state;

    #[derive(Clone, Debug)]
    struct TestAcceptor(Arc<problem::MipProblem>);

    impl acceptor::Acceptor for TestAcceptor {
        type Witness = point::Point;

        fn accept(
            &self,
            point: &point::Point,
            _meter: &mut work::Meter,
        ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
            if !lexicographic::Lexicographic::new(&self.0).meets(point) {
                return Err(acceptor::Refusal::new());
            }
            let r = self.rank(point);

            Ok(proof::Accepted::new(point.clone(), r))
        }

        fn rank(&self, witness: &point::Point) -> solution::Rank {
            let levels = lexicographic::Lexicographic::new(&self.0)
                .values(witness)
                .into_iter()
                .map(value::Value::from)
                .collect();

            solution::Rank::new(levels, Vec::new())
        }
    }

    impl hold::HoldLowering for TestAcceptor {
        fn hold(
            &self,
            _level: level::Id,
            _limit: i128,
        ) -> Result<milp_core::space::hold::Effect, invariant::Error> {
            Ok(milp_core::space::hold::Effect::default())
        }

        fn cap(
            &self,
            _level: level::Id,
            _limit: i128,
        ) -> Result<milp_core::space::hold::Effect, invariant::Error> {
            Ok(milp_core::space::hold::Effect::default())
        }

        fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    impl space::Space for TestAcceptor {}

    #[derive(Clone, Debug)]
    struct TestHook(Arc<problem::MipProblem>);

    impl ledger::Hook for TestHook {
        type Witness = point::Point;
        type Rank = solution::Rank;

        fn rank(&self, witness: &point::Point, level: level::Id) -> Option<solution::Rank> {
            assert!(
                lexicographic::Lexicographic::new(&self.0).meets(witness),
                "guided repair offered infeasible point: {witness:?}"
            );
            let values = lexicographic::Lexicographic::new(&self.0).values(witness);
            let at = values.get(level.slot()).copied()?;

            Some(solution::Rank::new(
                vec![value::Value::from(at)],
                Vec::new(),
            ))
        }

        fn value(&self, rank: &solution::Rank) -> value::Value {
            rank.value().unwrap_or(value::Value::from(i128::MAX))
        }

        fn participation(&self, _witness: &point::Point) -> levels::Participation {
            levels::Participation::Taking
        }
    }

    fn covering_problem(seed: u64, rows: usize, sites: usize) -> Arc<problem::MipProblem> {
        let program =
            covering::Covering::draw(seed, rows, sites, covering::Mix::Many, covering::Aim::Cost);

        Arc::new(program.problem().expect("drawn covering problem"))
    }

    fn small_opener_problem() -> Arc<problem::MipProblem> {
        // Two binary openers y0 (cost 10) and y1 (cost 3) gating integer x0, x1 covering demand >= 2.
        let mut b = builder::Builder::new();
        let bin = engine_column::Bounds::new(0, 1).unwrap();
        let qty = engine_column::Bounds::new(0, 3).unwrap();
        let y0 = b.column(bin, column::Integrality::Integer).unwrap();
        let y1 = b.column(bin, column::Integrality::Integer).unwrap();
        let x0 = b.column(qty, column::Integrality::Integer).unwrap();
        let x1 = b.column(qty, column::Integrality::Integer).unwrap();
        let orig = row::Origin::Model(row::Tag::new(0));
        b.row(vec![(x0, 1), (y0, -3)], engine_row::Range::AtMost(0), orig)
            .unwrap();
        b.row(vec![(x1, 1), (y1, -3)], engine_row::Range::AtMost(0), orig)
            .unwrap();
        b.row(vec![(x0, 1), (x1, 1)], engine_row::Range::AtLeast(2), orig)
            .unwrap();
        let obj = b
            .objective(vec![(y0, 10), (y1, 3), (x0, 1), (x1, 1)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();

        Arc::new(b.build())
    }

    fn make_state(
        problem: &Arc<problem::MipProblem>,
        job: Option<job::Job>,
    ) -> state::MipState<kept::Kept<TestHook>> {
        let first = level::Id::new(0);
        let mut st = state::MipState::new(
            kept::Kept::new(TestHook(Arc::clone(problem)), first),
            level::View::new(first, level::Position::Last),
            method::Kind::BranchAndBound,
        );
        if let Some(job) = job {
            st.lend(job);
        }

        st
    }

    fn make_build(problem: &Arc<problem::MipProblem>) -> member::Build<'static, TestAcceptor> {
        let p = Arc::clone(problem);
        Box::new(move || Ok(Some((Arc::clone(&p), TestAcceptor(Arc::clone(&p)), 0_u64))))
    }

    fn make_counting_build(
        problem: &Arc<problem::MipProblem>,
        calls: &Arc<AtomicU64>,
    ) -> member::Build<'static, TestAcceptor> {
        let p = Arc::clone(problem);
        let calls = Arc::clone(calls);
        Box::new(move || {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(Some((Arc::clone(&p), TestAcceptor(Arc::clone(&p)), 0_u64)))
        })
    }

    #[test]
    fn guided_repair_recovers_exact_optimum_via_both_relaxed_and_lowest_guides() {
        let prob = small_opener_problem();
        let (exact_rank, _) = lexicographic::Lexicographic::new(&prob)
            .best(0)
            .expect("feasible");
        let optimal = exact_rank.value().unwrap();
        assert_eq!(optimal, value::Value::from(5)); // y1=1, x1=2 -> 3 + 2 = 5

        // Path 1: unrooted (no LP steer) -> lowest-box start
        let mut st_lowest = make_state(&prob, None);
        let mut pass_lowest = guided_repair::GuidedRepair::new(
            make_build(&prob),
            work::Weights::default(),
            work::Units::new(8_192),
            net::SafetyNet::Off,
        );
        let spent_lowest = pass_lowest
            .polish(&mut st_lowest, None, work::Units::new(0))
            .unwrap();
        assert!(spent_lowest.get() > 0);
        assert_eq!(st_lowest.value(), Some(optimal));

        // Path 2: rooted LP steer -> lowest-box start with scaled LP steering
        let mut st_relaxed = make_state(&prob, None);
        let mut pass_relaxed = guided_repair::GuidedRepair::new(
            make_build(&prob),
            work::Weights::default(),
            work::Units::new(8_192),
            net::SafetyNet::Off,
        );
        let lp_steer = member::Steer::Vertex(point::Relaxed::new(vec![0.0, 2.0 / 3.0, 0.0, 2.0]));
        let spent_relaxed = pass_relaxed
            .polish(&mut st_relaxed, Some(&lp_steer), work::Units::new(16_384))
            .unwrap();
        assert!(spent_relaxed.get() > 0);
        assert_eq!(st_relaxed.value(), Some(optimal));

        // Idempotency: a second call at the same (level, held) does zero work.
        let repeat = pass_relaxed
            .polish(&mut st_relaxed, Some(&lp_steer), work::Units::new(32_768))
            .unwrap();
        assert_eq!(repeat, work::Units::new(0));
    }

    #[test]
    fn guided_repair_skips_when_collecting_proofs_or_proven_or_net_fired() {
        static READS: AtomicU64 = AtomicU64::new(0);
        let prob = small_opener_problem();

        // Proof collection active -> skips completely with zero work.
        let mut st_cert = make_state(&prob, None);
        st_cert.domain_mut().collect(memory::Bytes::new(1 << 20));
        let mut pass = guided_repair::GuidedRepair::new(
            make_build(&prob),
            work::Weights::default(),
            work::Units::new(8_192),
            net::SafetyNet::Off,
        );
        let spent = pass
            .polish(&mut st_cert, None, work::Units::new(0))
            .unwrap();
        assert_eq!(spent, work::Units::new(0));
        assert!(st_cert.incumbent().is_none());

        // Proven infeasible -> skips completely with zero work.
        let mut st_inf = make_state(&prob, None);
        st_inf.raise(proof::Proven::Infeasible);
        let spent = pass.polish(&mut st_inf, None, work::Units::new(0)).unwrap();
        assert_eq!(spent, work::Units::new(0));

        // Safety net already fired -> skips completely with zero work.
        let mut st_net = make_state(&prob, None);
        let mut pass_net = guided_repair::GuidedRepair::new(
            make_build(&prob),
            work::Weights::default(),
            work::Units::new(8_192),
            net::SafetyNet::Checks(net::Countdown::new(&READS, 1)),
        );
        let spent = pass_net
            .polish(&mut st_net, None, work::Units::new(0))
            .unwrap();
        assert_eq!(spent, work::Units::new(0));
        assert!(st_net.incumbent().is_none());
    }

    #[test]
    fn guided_repair_recovers_feasible_incumbent_on_covering_problem_and_respects_job_limit() {
        let prob = covering_problem(1, 25, 15);
        let run_with_limit = |lim: work::Limit| {
            let j = job::Job::new(lim, None);
            let mut st = make_state(&prob, Some(j.clone()));
            let mut pass = guided_repair::GuidedRepair::new(
                make_build(&prob),
                work::Weights::default(),
                work::Units::new(1_024),
                net::SafetyNet::Off,
            );
            let spent = pass.polish(&mut st, None, work::Units::new(0)).unwrap();
            (spent, st.value(), j.stopped())
        };

        let (spent_full, val_full, stopped_full) = run_with_limit(work::Limit::Off);
        assert!(spent_full.get() > 0);
        assert!(
            val_full.is_some(),
            "lowest-box start must recover a feasible point"
        );
        assert!(stopped_full.is_none());

        // Deterministic repeatability.
        let (spent_repeat, val_repeat, _) = run_with_limit(work::Limit::Off);
        assert_eq!(spent_full, spent_repeat);
        assert_eq!(val_full, val_repeat);

        // Hard job limit stops guided repair cleanly.
        let (spent_tiny, _, stopped_tiny) = run_with_limit(work::Limit::At(work::Units::new(1)));
        assert!(stopped_tiny.is_some());
        assert!(spent_tiny <= spent_full);
    }

    #[test]
    fn switch_default_is_off() {
        assert_eq!(guided_repair::Switch::default(), guided_repair::Switch::Off);
        assert!(!guided_repair::Switch::Off.is_on());
        assert!(guided_repair::Switch::On.is_on());
    }

    #[test]
    fn guided_repair_skips_tied_level_and_preserves_tie_search() {
        let prob = small_opener_problem();
        let mut st = make_state(&prob, None);
        let optimal_pt = point::Point::new(vec![0, 1, 0, 2]);
        let optimal_rank = solution::Rank::new(vec![value::Value::from(5)], Vec::new());
        let sol = solution::Solution::new(
            optimal_pt.clone(),
            optimal_rank.clone(),
            proof::Accepted::new(optimal_pt, optimal_rank),
        );
        st.offer(sol);
        st.raise(proof::Proven::Bound(value::Value::from(5)));
        assert_eq!(st.reading().closed(), state::Closure::Tied);

        let mut pass = guided_repair::GuidedRepair::new(
            make_build(&prob),
            work::Weights::default(),
            work::Units::new(8_192),
            net::SafetyNet::Off,
        );
        let spent = pass
            .polish(&mut st, None, work::Units::new(65_536))
            .unwrap();
        assert_eq!(spent, work::Units::new(0));
        assert_eq!(st.spent(), work::Units::new(0));
        assert_eq!(st.reading().closed(), state::Closure::Tied);
    }

    #[test]
    fn guided_repair_does_not_double_book_setup_and_improvement() {
        let prob = small_opener_problem();
        let mut st = make_state(&prob, None);
        let mut pass = guided_repair::GuidedRepair::new(
            make_build(&prob),
            work::Weights::default(),
            work::Units::new(8_192),
            net::SafetyNet::Off,
        );
        let spent = pass.polish(&mut st, None, work::Units::new(0)).unwrap();
        assert!(spent.get() > 0);
        let recorded = st.domain().ledger().tally();
        assert_eq!(recorded.setup(), work::Units::new(0));
        assert_eq!(recorded.improvement(), spent);
    }

    #[test]
    fn guided_repair_uses_rival_policy_on_held_level() {
        // Symmetric openers y0 and y1 both cost 3: [1, 0, 2, 0] and [0, 1, 0, 2] both have value 5.
        let mut b = builder::Builder::new();
        let bin = engine_column::Bounds::new(0, 1).unwrap();
        let qty = engine_column::Bounds::new(0, 3).unwrap();
        let y0 = b.column(bin, column::Integrality::Integer).unwrap();
        let y1 = b.column(bin, column::Integrality::Integer).unwrap();
        let x0 = b.column(qty, column::Integrality::Integer).unwrap();
        let x1 = b.column(qty, column::Integrality::Integer).unwrap();
        let orig = row::Origin::Model(row::Tag::new(0));
        b.row(vec![(x0, 1), (y0, -3)], engine_row::Range::AtMost(0), orig)
            .unwrap();
        b.row(vec![(x1, 1), (y1, -3)], engine_row::Range::AtMost(0), orig)
            .unwrap();
        b.row(vec![(x0, 1), (x1, 1)], engine_row::Range::AtLeast(2), orig)
            .unwrap();
        let obj = b
            .objective(vec![(y0, 3), (y1, 3), (x0, 1), (x1, 1)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(b.build());

        // Hook whose tie coordinate strictly prefers y0 = 0 over y0 = 1 at the same objective value.
        #[derive(Clone, Debug)]
        struct TieHook(Arc<problem::MipProblem>);
        impl ledger::Hook for TieHook {
            type Witness = point::Point;
            type Rank = solution::Rank;

            fn rank(&self, witness: &point::Point, level: level::Id) -> Option<solution::Rank> {
                let values = lexicographic::Lexicographic::new(&self.0).values(witness);
                let at = values.get(level.slot()).copied()?;
                let tie = witness.values().first().copied().unwrap_or(0);

                Some(solution::Rank::new(vec![value::Value::from(at)], vec![tie]))
            }

            fn value(&self, rank: &solution::Rank) -> value::Value {
                rank.value().unwrap_or(value::Value::from(i128::MAX))
            }

            fn participation(&self, _witness: &point::Point) -> levels::Participation {
                levels::Participation::Taking
            }
        }

        let first = level::Id::new(0);
        let mut st = state::MipState::new(
            kept::Kept::new(TieHook(Arc::clone(&prob)), first),
            level::View::new(first, level::Position::Last),
            method::Kind::BranchAndBound,
        );
        let held_pt = point::Point::new(vec![1, 0, 2, 0]);
        let held_rank = solution::Rank::new(vec![value::Value::from(5)], vec![1]);
        st.offer(solution::Solution::new(
            held_pt.clone(),
            held_rank.clone(),
            proof::Accepted::new(held_pt.clone(), held_rank),
        ));

        let mut pass = guided_repair::GuidedRepair::new(
            make_build(&prob),
            work::Weights::default(),
            work::Units::new(8_192),
            net::SafetyNet::Off,
        );
        let lp_steer = member::Steer::Vertex(point::Relaxed::new(vec![0.0, 1.0, 0.0, 2.0]));
        let spent = pass
            .polish(&mut st, Some(&lp_steer), work::Units::new(65_536))
            .unwrap();
        assert!(spent.get() > 0);
        assert_eq!(st.value(), Some(value::Value::from(5)));
        assert_eq!(
            st.incumbent().unwrap().solution().point(),
            &held_pt,
            "equal-value rival must not replace an existing incumbent"
        );
    }

    #[test]
    fn guided_repair_checks_polish_point_when_limit_crossed_on_guide_or_final_grain() {
        let prob = small_opener_problem();
        let j = job::Job::new(work::Limit::At(work::Units::new(1)), None);
        let mut st = make_state(&prob, Some(j.clone()));
        let mut pass = guided_repair::GuidedRepair::new(
            make_build(&prob),
            work::Weights::default(),
            work::Units::new(8_192),
            net::SafetyNet::Off,
        );
        let spent = pass.polish(&mut st, None, work::Units::new(0)).unwrap();
        assert!(spent.get() > 0);
        assert!(
            j.stopped().is_some(),
            "hard job limit crossed during guide or final grain must set job.stopped()"
        );
    }

    #[test]
    fn guided_repair_gap_gate_skips_within_one_third_and_runs_otherwise() {
        let prob = small_opener_problem();
        // [1, 0, 2, 0] is feasible with value 12 (y0=10, x0=2); optimal is 5.
        let offer_12 = |st: &mut state::MipState<kept::Kept<TestHook>>| {
            let pt = point::Point::new(vec![1, 0, 2, 0]);
            let r = solution::Rank::new(vec![value::Value::from(12)], Vec::new());
            st.offer(solution::Solution::new(
                pt.clone(),
                r.clone(),
                proof::Accepted::new(pt, r),
            ));
        };

        // Exact 1/3 boundary: (12 - 9) * 3 = 9 <= 9 -> skips in 0 work without building or marking ran.
        {
            let calls = Arc::new(AtomicU64::new(0));
            let mut pass = guided_repair::GuidedRepair::new(
                make_counting_build(&prob, &calls),
                work::Weights::default(),
                work::Units::new(8_192),
                net::SafetyNet::Off,
            );
            let mut st_tight = make_state(&prob, None);
            offer_12(&mut st_tight);
            st_tight.raise(proof::Proven::Bound(value::Value::from(9)));
            let spent = pass
                .polish(&mut st_tight, None, work::Units::new(65_536))
                .unwrap();
            assert_eq!(spent, work::Units::new(0));
            assert_eq!(st_tight.spent(), work::Units::new(0));
            assert_eq!(calls.load(Ordering::Relaxed), 0);

            // Because the gap gate returns before marking `self.ran`, the same pass instance still
            // runs on a state at the same `(level, held)` whose gap exceeds 1/3.
            let mut st_wide = make_state(&prob, None);
            offer_12(&mut st_wide);
            st_wide.raise(proof::Proven::Bound(value::Value::from(8)));
            let spent = pass
                .polish(&mut st_wide, None, work::Units::new(65_536))
                .unwrap();
            assert!(spent.get() > 0);
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(st_wide.value(), Some(value::Value::from(5)));
        }

        // Strictly inside 1/3: (12 - 10) * 3 = 6 <= 10 -> skips in 0 work.
        {
            let calls = Arc::new(AtomicU64::new(0));
            let mut pass = guided_repair::GuidedRepair::new(
                make_counting_build(&prob, &calls),
                work::Weights::default(),
                work::Units::new(8_192),
                net::SafetyNet::Off,
            );
            let mut st = make_state(&prob, None);
            offer_12(&mut st);
            st.raise(proof::Proven::Bound(value::Value::from(10)));
            let spent = pass
                .polish(&mut st, None, work::Units::new(65_536))
                .unwrap();
            assert_eq!(spent, work::Units::new(0));
            assert_eq!(calls.load(Ordering::Relaxed), 0);
        }

        // Runs when: value is None (with positive bound), bound is None, bound == 0, bound < 0,
        // or (value - bound) * 3 > bound.
        for (hold_val, bound) in [
            (false, Some(value::Value::from(5))),
            (true, None),
            (true, Some(value::Value::from(0))),
            (true, Some(value::Value::from(-5))),
            (true, Some(value::Value::from(8))),
        ] {
            let calls = Arc::new(AtomicU64::new(0));
            let mut pass = guided_repair::GuidedRepair::new(
                make_counting_build(&prob, &calls),
                work::Weights::default(),
                work::Units::new(8_192),
                net::SafetyNet::Off,
            );
            let mut st = make_state(&prob, None);
            if hold_val {
                offer_12(&mut st);
            }
            if let Some(bnd) = bound {
                st.raise(proof::Proven::Bound(bnd));
            }
            let spent = pass
                .polish(&mut st, None, work::Units::new(65_536))
                .unwrap();
            assert!(
                spent.get() > 0,
                "expected guided repair to run for hold_val={hold_val}, bound={bound:?}"
            );
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(st.value(), Some(value::Value::from(5)));
        }

        // Overflowing `(value - bound) * 3` must not falsely skip or panic.
        {
            let mut st = make_state(&prob, None);
            let pt = point::Point::new(vec![1, 0, 2, 0]);
            let r = solution::Rank::new(vec![value::Value::from(i128::MAX)], Vec::new());
            st.offer(solution::Solution::new(
                pt.clone(),
                r.clone(),
                proof::Accepted::new(pt, r),
            ));
            st.raise(proof::Proven::Bound(value::Value::from(1)));
            assert!(!guided_repair::GuidedRepair::<TestAcceptor>::within_gap(
                &st
            ));
        }

        // Any `val <= bnd` with `bnd > 0` (including extreme magnitudes where `val - bnd` would
        // underflow) must consistently report `within_gap == true`.
        for (val, bnd) in [(9_i128, 9_i128), (0, 10), (i128::MIN, i128::MAX)] {
            let mut st = make_state(&prob, None);
            let pt = point::Point::new(vec![1, 0, 2, 0]);
            let r = solution::Rank::new(vec![value::Value::from(val)], Vec::new());
            st.offer(solution::Solution::new(
                pt.clone(),
                r.clone(),
                proof::Accepted::new(pt, r),
            ));
            st.raise(proof::Proven::Bound(value::Value::from(bnd)));
            assert!(
                guided_repair::GuidedRepair::<TestAcceptor>::within_gap(&st),
                "expected within_gap == true for val={val}, bnd={bnd}"
            );
        }
    }

    #[test]
    fn guided_repair_executes_repair_loop_when_guide_units_exceed_allow_cap() {
        let prob = covering_problem(1, 50, 20);
        let weights = work::Weights::default();
        let width = u64::try_from(prob.columns().len()).unwrap();
        let guide_units = weights.polish(width);
        // With grain = 1, `allow_cap <= MOST_GRAINS * grain = 64` units.
        let grain = work::Units::new(1);
        let max_allow_cap = work::Units::new(64);
        assert!(
            guide_units > max_allow_cap,
            "test fixture must have guide_units ({}) > max allow_cap ({})",
            guide_units.get(),
            max_allow_cap.get()
        );

        let mut st = make_state(&prob, None);
        let mut pass = guided_repair::GuidedRepair::new(
            make_build(&prob),
            weights,
            grain,
            net::SafetyNet::Off,
        );
        let spent = pass.polish(&mut st, None, work::Units::new(0)).unwrap();
        assert!(
            spent > guide_units,
            "repair loop must execute past guide_units ({}) even when guide_units > allow_cap ({})",
            guide_units.get(),
            max_allow_cap.get()
        );
        assert!(
            st.value().is_some(),
            "repair loop must recover a feasible incumbent on large covering model"
        );
    }

    #[test]
    fn scaled_lp_steer_stays_below_start_threshold_preserves_order_and_sanitizes_floats() {
        // Unsteered (`None`) -> all 0.0 of exact width.
        let lowest = guided_repair::GuidedRepair::<TestAcceptor>::steer_values(5, None);
        assert_eq!(lowest, vec![0.0; 5]);

        // Steered (`Some`) with NaN, +Inf, -Inf, negative, -0.0, 0.0, fractional, > 1.0, and short len.
        let lp = member::Steer::Vertex(point::Relaxed::new(vec![
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -2.5,
            -0.0,
            0.0,
            0.01,
            0.25,
            0.5,
            0.75,
            1.0,
            5.0,
        ]));
        let values = guided_repair::GuidedRepair::<TestAcceptor>::steer_values(14, Some(&lp));
        assert_eq!(values.len(), 14);
        for &v in &values {
            assert!(v.is_finite());
            assert!(!v.is_sign_negative(), "must never emit -0.0 or negative");
            assert!(v <= 0.04, "scaled value {v} exceeded 0.04 ceiling");
            assert!(v < 0.05, "scaled value {v} must stay strictly below 0.05");
        }
        for &idx in &[0, 1, 2, 3, 4, 5, 12, 13] {
            assert_eq!(
                values.get(idx).copied(),
                Some(0.0),
                "slot {idx} should sanitize to 0.0"
            );
        }
        let at = |idx: usize| values.get(idx).copied().unwrap();
        assert!(at(6) > 0.0);
        assert!(at(6) < at(7));
        assert!(at(7) < at(8));
        assert!(at(8) < at(9));
        assert!(at(9) < at(10));
        assert_eq!(at(10), 0.04);
        assert_eq!(at(11), 0.04);

        // Truncates cleanly when `width < steer.len()`.
        let truncated = guided_repair::GuidedRepair::<TestAcceptor>::steer_values(8, Some(&lp));
        assert_eq!(truncated.len(), 8);
        assert_eq!(Some(truncated.as_slice()), values.get(..8));
    }
}
