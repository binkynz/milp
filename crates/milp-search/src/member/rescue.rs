//! Post-member feasibility rescue and deep objective-cutoff jump pass.
//!
//! # References
//!
//! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

pub(crate) mod cutoff {
    //! Incumbent-seeded objective-cutoff feasibility jump.
    //!
    //! # References
    //!
    //! - Bjørnar Luteberget, Giorgio Sartor (2023). Feasibility Jump: an LP-free Lagrangian MIP heuristic. Mathematical Programming Computation 15(2):365-388.

    use std::sync::Arc;
    use std::time::Instant;

    use milp_core::certificate::proof;
    use milp_core::control::{self, job, net, tally, work};
    use milp_core::invariant;
    use milp_core::model::{column, level, problem, row};
    use milp_core::space::shared::Shared as _;
    use milp_core::space::{self, hold, point, record};
    use milp_simplex::row as engine_row;

    use crate::heur::first::rows as table;
    use crate::heur::{self, candidate, draw, evaluator, jump};
    use crate::ledger::{self, kept};
    use crate::member::{self, polish};
    use crate::portfolio::method;
    use crate::state;
    use crate::tree::lowered;

    const CUTOFF_MAX_COLS: usize = 25_000;
    const CUTOFF_MIXED_MAX_COLS: usize = 15_000;
    const CUTOFF_MAX_NONZEROS: u64 = 400_000;
    const CUTOFF_MIXED_MAX_NONZEROS: u64 = 250_000;
    const CUTOFF_MIN_ENTRIES: u64 = 2_000_000;
    const CUTOFF_MAX_ENTRIES: u64 = 48_000_000;
    const CUTOFF_READINGS: u64 = 2_048;
    const CUTOFF_SAMPLE: u32 = 35;
    const CUTOFF_LARGE_SAMPLE: u32 = 64;
    const CUTOFF_MIXED_MAX_BROKEN: usize = 32;
    const CUTOFF_WEIGHT_CAP: u64 = 1 << 20;
    const CUTOFF_PASSES: usize = 12;
    const CUTOFF_ID: u32 = 16;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum VariableMix {
        PureInteger,
        Mixed,
    }

    impl VariableMix {
        pub(super) fn of(problem: &problem::MipProblem) -> VariableMix {
            match problem
                .columns()
                .iter()
                .any(|(_, c)| c.integrality() == column::Integrality::Continuous)
            {
                true => VariableMix::Mixed,
                false => VariableMix::PureInteger,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ShotOutcome {
        Unimproved,
        Improved,
    }

    struct ShotResult {
        spent: work::Units,
        read: u64,
        outcome: ShotOutcome,
    }

    #[derive(Clone, Copy)]
    struct ShotCap {
        planned: u64,
        limit: u64,
    }

    #[derive(Clone, Copy)]
    struct Budget {
        planned: u64,
        room: u64,
        pass: u64,
    }

    impl Budget {
        fn cap(self, divisor: u64, floor: u64) -> ShotCap {
            let planned = (self.planned / divisor).max(floor).min(self.planned);
            ShotCap {
                planned,
                limit: planned.min(self.room),
            }
        }

        fn full(self) -> ShotCap {
            ShotCap {
                planned: self.planned,
                limit: self.planned.min(self.room),
            }
        }

        fn record(
            &mut self,
            cap: ShotCap,
            read: u64,
            remaining_work: work::Units,
            weights: work::Weights,
        ) -> bool {
            self.planned = self.planned.saturating_sub(read);
            self.room = entries_for(remaining_work, weights);
            self.pass = self.pass.saturating_add(1);
            (cap.limit < cap.planned && read >= cap.limit) || self.room == 0
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Cutoff {
        weights: work::Weights,
        grain: work::Units,
        net: net::SafetyNet,
    }

    impl Cutoff {
        pub(crate) fn new(
            weights: work::Weights,
            grain: work::Units,
            net: net::SafetyNet,
        ) -> Cutoff {
            Cutoff {
                weights,
                grain,
                net,
            }
        }

        // Runs deep incumbent-seeded objective-cutoff feasibility jump on open levels.
        pub(crate) fn run<A, D>(
            &self,
            state: &mut state::MipState<kept::Kept<D>>,
            mip: &Arc<problem::MipProblem>,
            acceptor: &A,
            steer: Option<&member::Steer>,
            room: work::Units,
        ) -> Result<polish::PassOutcome, invariant::Error>
        where
            A: lowered::Lowered,
            D: ledger::Hook<Witness = A::Witness>,
        {
            if milp_core::space::shared::Shared::level(state).position() != level::Position::Last {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            let ncols = mip.columns().len();
            if ncols == 0 || ncols > CUTOFF_MAX_COLS {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            let mix = VariableMix::of(mip);
            if mix == VariableMix::Mixed && ncols > CUTOFF_MIXED_MAX_COLS {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            let nonzeros = problem_nonzeros(mip);
            if nonzeros == 0
                || nonzeros > CUTOFF_MAX_NONZEROS
                || (mix == VariableMix::Mixed && nonzeros > CUTOFF_MIXED_MAX_NONZEROS)
            {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }

            let level_id = state.level().id();
            let Some(listed_level) = mip.objectives().level(level_id) else {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            };
            let Some(obj) = mip.objectives().objective(listed_level.objective()) else {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            };
            let obj_terms: Vec<(column::Id, i64)> = obj.terms().to_vec();
            if obj_terms.is_empty() {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            let obj_offset = listed_level.offset();
            let Some((mut cur_linear, mut inc_seed)) =
                current_incumbent_linear(state, acceptor, &obj_terms, obj_offset, mix)
            else {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            };
            let bnd_linear = match milp_core::space::shared::Shared::bound(state) {
                Some(proof::Proven::Bound(val)) => {
                    let raw = match mix {
                        VariableMix::Mixed => val.floor(),
                        VariableMix::PureInteger => val.ceil(),
                    };
                    Some(raw.saturating_sub(obj_offset))
                }
                _ => None,
            };
            if bnd_linear.is_some_and(|b| cur_linear <= b) {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }
            if mix == VariableMix::Mixed {
                let Some(bnd) = bnd_linear else {
                    return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
                };
                let gap = cur_linear.saturating_sub(bnd);
                let scale = cur_linear.saturating_abs().max(bnd.saturating_abs()).max(1);
                // Restrict mixed cutoff-jump to near-proven instances (`<= 20` units or `<= 5%` gap).
                if gap > 20 && gap.saturating_mul(20) > scale {
                    return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
                }
            }
            if room.get() == 0 {
                return Ok(polish::PassOutcome::ExhaustedPast(work::Units::new(0)));
            }
            if self.stopped(state) {
                return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
            }

            let (problem, caps, lowering) = capped_problem(mip, acceptor, state, self.weights)?;
            let mut spent = work::Units::new(0);
            if lowering.get() > 0 {
                milp_core::space::shared::Shared::count(state, tally::Tally::charged(lowering));
                state.charge(lowering);
                spent = spent.add(lowering);
            }
            if self.stopped(state) {
                return Ok(polish::PassOutcome::Completed(spent));
            }
            if room.less(spent).get() == 0 {
                return Ok(polish::PassOutcome::ExhaustedPast(spent));
            }
            let base_rows = table::Rows::new(&problem, &caps, &[]);
            if base_rows.emptied() {
                return Ok(polish::PassOutcome::Completed(spent));
            }
            let bounds: Vec<(i64, i64)> = base_rows.boxes().to_vec();
            if mix == VariableMix::Mixed
                && let Some(steer) = steer
            {
                merge_continuous_steer(mip, &bounds, steer.point(), &mut inc_seed);
            }
            let init_est = nonzeros
                .saturating_mul(4)
                .saturating_add(u64::try_from(ncols).unwrap_or(u64::MAX));
            // Planned entry and idle caps depend only on problem structure; `room` only truncates
            // execution as a strict prefix and halts the pass once reached.
            let mut budget = Budget {
                planned: nonzeros
                    .saturating_mul(CUTOFF_READINGS)
                    .clamp(CUTOFF_MIN_ENTRIES, CUTOFF_MAX_ENTRIES),
                room: entries_for(room.less(spent), self.weights),
                pass: 0,
            };
            let min_shot = init_est.saturating_add(128_000);
            if budget.planned < init_est.saturating_add(64_000) {
                return Ok(polish::PassOutcome::Completed(spent));
            }
            if budget.room == 0 {
                return Ok(polish::PassOutcome::ExhaustedPast(spent));
            }

            if let Some(bnd) = bnd_linear
                && cur_linear > bnd
                && cur_linear.saturating_sub(bnd) <= 20
            {
                if self.stopped(state) {
                    return Ok(polish::PassOutcome::Completed(spent));
                }
                let cap = budget.cap(3, min_shot);
                if cap.limit == 0 {
                    return Ok(polish::PassOutcome::ExhaustedPast(spent));
                }
                let shot = self.jump_target(
                    state,
                    (&problem, mip, acceptor, mix),
                    (&bounds, &inc_seed),
                    (&obj_terms, bnd),
                    (cap, budget.pass),
                );
                spent = spent.add(shot.spent);
                if budget.record(cap, shot.read, room.less(spent), self.weights) {
                    return Ok(polish::PassOutcome::ExhaustedPast(spent));
                }
                if !milp_core::space::shared::Shared::open(state) || self.stopped(state) {
                    return Ok(polish::PassOutcome::Completed(spent));
                }
                if shot.outcome == ShotOutcome::Improved
                    && let Some((new_lin, mut new_vec)) =
                        current_incumbent_linear(state, acceptor, &obj_terms, obj_offset, mix)
                {
                    if mix == VariableMix::Mixed
                        && let Some(steer) = steer
                    {
                        merge_continuous_steer(mip, &bounds, steer.point(), &mut new_vec);
                    }
                    (cur_linear, inc_seed) = (new_lin, new_vec);
                }
                if cur_linear > bnd
                    && let Some(steer) = steer
                    && budget.planned >= min_shot
                {
                    if self.stopped(state) {
                        return Ok(polish::PassOutcome::Completed(spent));
                    }
                    let lp_seed = steer_seed(&bounds, steer.point(), 0.5);
                    let cap2 = budget.cap(3, min_shot);
                    if cap2.limit == 0 {
                        return Ok(polish::PassOutcome::ExhaustedPast(spent));
                    }
                    let shot2 = self.jump_target(
                        state,
                        (&problem, mip, acceptor, mix),
                        (&bounds, &lp_seed),
                        (&obj_terms, bnd),
                        (cap2, budget.pass),
                    );
                    spent = spent.add(shot2.spent);
                    if budget.record(cap2, shot2.read, room.less(spent), self.weights) {
                        return Ok(polish::PassOutcome::ExhaustedPast(spent));
                    }
                    if !milp_core::space::shared::Shared::open(state) || self.stopped(state) {
                        return Ok(polish::PassOutcome::Completed(spent));
                    }
                    if shot2.outcome == ShotOutcome::Improved
                        && let Some((new_lin, mut new_vec)) =
                            current_incumbent_linear(state, acceptor, &obj_terms, obj_offset, mix)
                    {
                        if mix == VariableMix::Mixed {
                            merge_continuous_steer(mip, &bounds, steer.point(), &mut new_vec);
                        }
                        (cur_linear, inc_seed) = (new_lin, new_vec);
                    } else if shot2.outcome == ShotOutcome::Unimproved
                        && cur_linear > bnd
                        && budget.planned >= min_shot
                    {
                        let mid_target =
                            cur_linear.saturating_sub((cur_linear.saturating_sub(bnd) / 2).max(1));
                        if mid_target > bnd {
                            if self.stopped(state) {
                                return Ok(polish::PassOutcome::Completed(spent));
                            }
                            let cap_mid = budget.cap(3, min_shot);
                            if cap_mid.limit == 0 {
                                return Ok(polish::PassOutcome::ExhaustedPast(spent));
                            }
                            let mid_shot = self.jump_target(
                                state,
                                (&problem, mip, acceptor, mix),
                                (&bounds, &lp_seed),
                                (&obj_terms, mid_target),
                                (cap_mid, budget.pass),
                            );
                            spent = spent.add(mid_shot.spent);
                            if budget.record(cap_mid, mid_shot.read, room.less(spent), self.weights)
                            {
                                return Ok(polish::PassOutcome::ExhaustedPast(spent));
                            }
                            if !milp_core::space::shared::Shared::open(state) || self.stopped(state)
                            {
                                return Ok(polish::PassOutcome::Completed(spent));
                            }
                            if mid_shot.outcome == ShotOutcome::Improved
                                && let Some((new_lin, mut new_vec)) = current_incumbent_linear(
                                    state, acceptor, &obj_terms, obj_offset, mix,
                                )
                            {
                                if mix == VariableMix::Mixed {
                                    merge_continuous_steer(
                                        mip,
                                        &bounds,
                                        steer.point(),
                                        &mut new_vec,
                                    );
                                }
                                (cur_linear, inc_seed) = (new_lin, new_vec);
                            }
                        }
                    }
                }
            }

            // Iterative incumbent-seeded improving shots marching toward the proven bound.
            let mut stall_retries = 0_u8;
            for _ in 0..CUTOFF_PASSES {
                if budget.planned < init_est.saturating_add(64_000)
                    || !milp_core::space::shared::Shared::open(state)
                    || self.stopped(state)
                    || bnd_linear.is_some_and(|b| cur_linear <= b)
                {
                    break;
                }
                if budget.room == 0 {
                    return Ok(polish::PassOutcome::ExhaustedPast(spent));
                }
                let gap = bnd_linear.map_or(1, |b| cur_linear.saturating_sub(b).max(1));
                let step = (gap / 10).max(1);
                let target = cur_linear.saturating_sub(step);
                let cap = budget.cap(2, min_shot);
                let shot = self.jump_target(
                    state,
                    (&problem, mip, acceptor, mix),
                    (&bounds, &inc_seed),
                    (&obj_terms, target),
                    (cap, budget.pass),
                );
                spent = spent.add(shot.spent);
                if budget.record(cap, shot.read, room.less(spent), self.weights) {
                    return Ok(polish::PassOutcome::ExhaustedPast(spent));
                }
                if self.stopped(state) {
                    break;
                }
                if shot.outcome == ShotOutcome::Unimproved {
                    if step > 1 && budget.planned >= init_est.saturating_add(64_000) {
                        if budget.room == 0 {
                            return Ok(polish::PassOutcome::ExhaustedPast(spent));
                        }
                        let fallback = budget.full();
                        let retry = self.jump_target(
                            state,
                            (&problem, mip, acceptor, mix),
                            (&bounds, &inc_seed),
                            (&obj_terms, cur_linear.saturating_sub(1)),
                            (fallback, budget.pass),
                        );
                        spent = spent.add(retry.spent);
                        if budget.record(fallback, retry.read, room.less(spent), self.weights) {
                            return Ok(polish::PassOutcome::ExhaustedPast(spent));
                        }
                        if retry.outcome == ShotOutcome::Unimproved || self.stopped(state) {
                            break;
                        }
                    } else if gap <= 20
                        && stall_retries < 2
                        && budget.planned >= init_est.saturating_add(64_000)
                    {
                        // Retry from the current incumbent with a fresh RNG pass seed when the
                        // remaining gap is small (`<= 20`), rather than abandoning immediately.
                        stall_retries = stall_retries.saturating_add(1);
                        continue;
                    } else {
                        break;
                    }
                }
                let Some((new_lin, mut new_vec)) =
                    current_incumbent_linear(state, acceptor, &obj_terms, obj_offset, mix)
                else {
                    break;
                };
                if new_lin >= cur_linear {
                    break;
                }
                if mix == VariableMix::Mixed
                    && let Some(steer) = steer
                {
                    merge_continuous_steer(mip, &bounds, steer.point(), &mut new_vec);
                }
                cur_linear = new_lin;
                inc_seed = new_vec;
                stall_retries = 0;
            }

            Ok(polish::PassOutcome::Completed(spent))
        }

        fn jump_target<A, D>(
            &self,
            state: &mut state::MipState<kept::Kept<D>>,
            (problem, mip, acceptor, mix): (
                &problem::MipProblem,
                &problem::MipProblem,
                &A,
                VariableMix,
            ),
            (bounds, seed): (&[(i64, i64)], &[i64]),
            (obj_terms, target): (&[(column::Id, i64)], i128),
            (cap, pass_idx): (ShotCap, u64),
        ) -> ShotResult
        where
            A: lowered::Lowered,
            D: ledger::Hook<Witness = A::Witness>,
        {
            let extra = [crate::heur::first::Limit::new(obj_terms.to_vec(), target)];
            let rows = Arc::new(table::Rows::with_bounds(problem, bounds, &extra));
            let sample = if problem.columns().len() > 4_000
                || (mix == VariableMix::Mixed && problem.columns().len() > 2_000)
            {
                CUTOFF_LARGE_SAMPLE
            } else {
                CUTOFF_SAMPLE
            };
            let limits = jump::Limits {
                sample,
                idle: (cap.planned / 3).max(64_000),
                total: cap.limit,
                weight_cap: CUTOFF_WEIGHT_CAP,
            };
            let seed_words = [
                0x5245_5343_5545_0003_u64,
                u64::from(state.level().id().get()),
                pass_idx,
            ];
            let took = Instant::now();
            let mut walker = jump::Jump::seeded(
                rows,
                heur::Id::new(CUTOFF_ID),
                (limits, draw::Draw::seeded(&seed_words)),
                (self.grain, self.weights),
                seed,
            );
            let mut pace = job::Pace::new(
                state.job(),
                control::Point::Polish,
                work::Grain::new(self.grain, self.grain),
            );
            let weights = self.weights;
            let net = self.net;
            let (found, broken, read) = walker.run_paced(|delta| {
                pace.meter(
                    tally::Tally::polished(delta)
                        .add(tally::Tally::improved(weights.polish(delta))),
                );
                pace.did() != job::Verdict::Go || net.fired()
            });
            drop(pace);
            let mut spent = self.weights.polish(read);
            if read > 0 || spent.get() > 0 {
                milp_core::space::shared::Shared::count(
                    state,
                    tally::Tally::polished(read).add(tally::Tally::improved(spent)),
                );
                state.charge(spent);
            }
            milp_core::space::record::Recorder::time(
                state.domain_mut(),
                record::Span::Action(took.elapsed()),
            );
            let mut outcome = ShotOutcome::Unimproved;
            if let Some(point) = found
                && !self.stopped(state)
                && (broken == 0 || (mix == VariableMix::Mixed && broken <= CUTOFF_MIXED_MAX_BROKEN))
            {
                let before = state.value();
                let candidate = match mix == VariableMix::Mixed || broken > 0 {
                    true => candidate::Candidate::Integral(point),
                    false => candidate::Candidate::Complete(point),
                };
                let eval_work = submit_candidate(
                    state,
                    mip,
                    acceptor,
                    candidate,
                    self.grain,
                    method::Kind::Improvement,
                );
                spent = spent.add(eval_work);
                outcome = match (before, state.value()) {
                    (Some(prev), Some(now)) if now < prev => ShotOutcome::Improved,
                    (None, Some(_)) => ShotOutcome::Improved,
                    _ => ShotOutcome::Unimproved,
                };
            }

            ShotResult {
                spent,
                read,
                outcome,
            }
        }

        fn stopped<D: ledger::Hook>(&self, state: &state::MipState<kept::Kept<D>>) -> bool {
            self.net.fired()
                || state
                    .job()
                    .is_some_and(|job| job.at(control::Point::Polish) != job::Verdict::Go)
        }
    }

    pub(crate) fn entries_for(work: work::Units, weights: work::Weights) -> u64 {
        let rate = u64::from(weights.polish_per_64.max(1));
        work.get()
            .saturating_mul(64)
            .checked_div(rate)
            .unwrap_or(u64::MAX)
    }

    pub(crate) fn steer_seed(
        bounds: &[(i64, i64)],
        relaxed: &point::Relaxed,
        threshold: f64,
    ) -> Vec<i64> {
        bounds
            .iter()
            .enumerate()
            .map(|(slot, &(lo, hi))| {
                let v = u32::try_from(slot)
                    .ok()
                    .and_then(|id| relaxed.value(column::Id::new(id)))
                    .unwrap_or(0.0);
                if !v.is_finite() {
                    return 0_i64.clamp(lo, hi.max(lo));
                }
                let rounded = if lo == 0 && hi == 1 {
                    i64::from(v >= threshold)
                } else {
                    v.round().clamp(lo as f64, hi as f64) as i64
                };
                rounded.clamp(lo, hi.max(lo))
            })
            .collect()
    }

    pub(crate) fn submit_candidate<A, D>(
        state: &mut state::MipState<kept::Kept<D>>,
        mip: &problem::MipProblem,
        acceptor: &A,
        candidate: candidate::Candidate,
        grain: work::Units,
        kind: method::Kind,
    ) -> work::Units
    where
        A: lowered::Lowered,
        D: ledger::Hook<Witness = A::Witness>,
    {
        let took = Instant::now();
        let mut meter = work::Meter::default();
        let mut pace = job::Pace::new(
            state.job(),
            control::Point::Polish,
            work::Grain::new(grain, grain),
        );
        if let Ok(evaluated) = evaluator::Evaluator.evaluate_paced(
            candidate,
            mip,
            (&space::Identity, acceptor),
            None,
            (&mut meter, &mut pace),
        ) && let Some(solution) = evaluated.outward(acceptor)
        {
            if state.value().is_some() {
                member::Rival::new(solution, kind).offer(state);
            } else {
                state.advancing(kind);
                let _ = milp_core::space::shared::Shared::offer(state, solution);
            }
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(took.elapsed()),
        );
        let spent = meter.spent();
        if spent.get() > 0 || meter.tally() != tally::Tally::default() {
            milp_core::space::shared::Shared::count(
                state,
                meter.tally().counts().add(tally::Tally::improved(spent)),
            );
            state.charge(spent);
        }

        spent
    }

    pub(crate) fn capped_problem<A, D>(
        mip: &Arc<problem::MipProblem>,
        acceptor: &A,
        state: &mut state::MipState<kept::Kept<D>>,
        weights: work::Weights,
    ) -> Result<(Arc<problem::MipProblem>, hold::Caps, work::Units), invariant::Error>
    where
        A: lowered::Lowered,
        D: ledger::Hook<Witness = A::Witness>,
    {
        let (caps, lowering) = member::Lowered::of(mip, acceptor, state, weights)?;
        let added = unlisted_holds(mip, state.held());
        let problem = match added.is_empty() {
            true => Arc::clone(mip),
            false => append_rows(mip, added).map_or_else(|| Arc::clone(mip), Arc::new),
        };

        Ok((problem, hold::Caps::new(caps.rows, caps.columns), lowering))
    }

    fn unlisted_holds(problem: &problem::MipProblem, held: &[hold::Hold]) -> Vec<row::Row> {
        held.iter()
            .filter_map(|listed| {
                let level = problem.objectives().level(listed.level())?;
                if level.row().is_some() {
                    return None;
                }
                let upper = listed.limit().ceil().checked_sub(level.offset())?;
                let terms = problem
                    .objectives()
                    .objective(level.objective())?
                    .terms()
                    .to_vec();

                Some(row::Row::new(
                    terms,
                    engine_row::Range::AtMost(i64::try_from(upper).ok()?),
                    row::Origin::Level(listed.level()),
                ))
            })
            .collect()
    }

    fn append_rows(
        problem: &problem::MipProblem,
        added: Vec<row::Row>,
    ) -> Option<problem::MipProblem> {
        problem::MipProblem::new(
            problem.columns().clone(),
            row::Rows::new(
                problem
                    .rows()
                    .iter()
                    .map(|(_, listed)| listed.clone())
                    .chain(added)
                    .collect(),
            ),
            problem.indicators().clone(),
            problem.objectives().clone(),
            problem.tie().clone(),
            problem.priorities().clone(),
            problem.annotations().clone(),
        )
        .keyed(problem.keys().clone())
        .ok()
    }

    fn current_incumbent_linear<A, D>(
        state: &state::MipState<kept::Kept<D>>,
        acceptor: &A,
        obj_terms: &[(column::Id, i64)],
        obj_offset: i128,
        mix: VariableMix,
    ) -> Option<(i128, Vec<i64>)>
    where
        A: lowered::Lowered,
        D: ledger::Hook<Witness = A::Witness>,
    {
        let inward = state
            .incumbent()
            .and_then(|inc| space::Space::exact_inward(acceptor, inc.solution().point().clone()))?;
        let linear = match mix {
            VariableMix::Mixed => state
                .value()
                .and_then(|v| v.ceil().checked_sub(obj_offset))
                .or_else(|| {
                    obj_terms.iter().try_fold(0_i128, |acc, &(col, coeff)| {
                        let val = inward.value(col)?;
                        acc.checked_add(i128::from(coeff).checked_mul(i128::from(val))?)
                    })
                })?,
            VariableMix::PureInteger => {
                obj_terms.iter().try_fold(0_i128, |acc, &(col, coeff)| {
                    let val = inward.value(col)?;
                    acc.checked_add(i128::from(coeff).checked_mul(i128::from(val))?)
                })?
            }
        };
        let seed = inward.values().to_vec();

        Some((linear, seed))
    }

    fn merge_continuous_steer(
        problem: &problem::MipProblem,
        bounds: &[(i64, i64)],
        relaxed: &point::Relaxed,
        seed: &mut [i64],
    ) {
        let lp_values = steer_seed(bounds, relaxed, 0.5);
        for (slot, ((_, col), out)) in problem.columns().iter().zip(seed.iter_mut()).enumerate() {
            if col.integrality() == column::Integrality::Continuous
                && let Some(&v) = lp_values.get(slot)
            {
                *out = v;
            }
        }
    }

    fn problem_nonzeros(problem: &problem::MipProblem) -> u64 {
        problem
            .rows()
            .iter()
            .map(|(_, r)| u64::try_from(r.terms().len()).unwrap_or(u64::MAX))
            .fold(0_u64, u64::saturating_add)
    }
}

use std::sync::Arc;
use std::time::Instant;

use milp_core::control::{self, job, net, tally, work};
use milp_core::invariant;
use milp_core::model::{level, problem};
use milp_core::space::shared::Shared as _;
use milp_core::space::{hold, record};

use crate::heur::first::rows as table;
use crate::heur::{self, candidate, draw, jump};
use crate::ledger::{self, kept};
use crate::member::{self, polish};
use crate::portfolio::method;
use crate::state;
use crate::tree::lowered;

/// Object-safe seam invoked after polish and neighbourhood passes to run post-member rescue.
pub trait Polish<D: ledger::Hook> {
    /// Runs post-member rescue on `state` within `beyond`, returning deterministic work charged and
    /// whether the pass was truncated by `beyond`.
    fn polish(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        steer: Option<&member::Steer>,
        beyond: work::Units,
    ) -> Result<polish::PassOutcome, invariant::Error>;
}

/// Whether the post-member feasibility and cutoff-jump rescue pass runs on open levels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Switch {
    /// Post-member rescue is disabled.
    #[default]
    Off,
    /// Run deep feasibility rescue on unheld open levels and cutoff-jump polish on held open levels.
    On,
}

impl Switch {
    /// Returns `true` when post-member rescue is enabled.
    pub fn is_on(self) -> bool {
        self == Switch::On
    }
}

/// Post-member rescue pass invoked on levels left open after members and neighbourhood search.
///
/// On unheld open levels (`incumbent.is_none()`), runs deep feasibility jump (followed by the
/// case's root-cut feasibility-pump rescue when still unheld). On held open last levels, runs
/// deep incumbent-seeded objective-cutoff jump on pure-integer problems. All effort draws
/// strictly from the remaining past-work allowance and is skipped when VIPR proof collection is
/// active.
pub struct Rescue<'p, A: lowered::Lowered> {
    build: member::Build<'p, A>,
    config: RescueConfig,
    ran: Option<HoldKey>,
}

impl<'p, A: lowered::Lowered> Rescue<'p, A> {
    const JUMP_ID: u32 = 15;
    const JUMP_SAMPLE: u32 = 35;
    const JUMP_READINGS: u64 = 4_096;
    const JUMP_IDLE_READINGS: u64 = 512;
    const JUMP_MAX_ENTRIES: u64 = 160_000_000;
    const JUMP_MIXED_MAX_COLS: usize = 50_000;
    const JUMP_PURE_MAX_ENTRIES: u64 = 4_000_000;
    const JUMP_WEIGHT_CAP: u64 = 1 << 20;
    const PURE_MAX_COLS: usize = 20_000;
    const PURE_MAX_NONZEROS: u64 = 350_000;

    /// Creates a post-member rescue pass from its problem builder, pricing weights, grain, and
    /// safety net.
    pub fn new(
        build: member::Build<'p, A>,
        weights: work::Weights,
        grain: work::Units,
        net: net::SafetyNet,
    ) -> Rescue<'p, A> {
        Rescue {
            build,
            config: RescueConfig {
                weights,
                grain: grain.max(work::Units::new(1)),
                net,
            },
            ran: None,
        }
    }

    /// Runs post-member rescue at most once per `(level, held)` when the level is open,
    /// uncertified, unhalted, and has remaining past-work allowance `beyond`.
    pub fn polish<D>(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        steer: Option<&member::Steer>,
        beyond: work::Units,
    ) -> Result<polish::PassOutcome, invariant::Error>
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        if state.domain().collected().is_some()
            || !milp_core::space::shared::Shared::open(state)
            || self.config.net.fired()
            || Rescue::<A>::halted(state)
        {
            return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
        }

        let key = HoldKey {
            level: state.level().id(),
            held: state.held().to_vec(),
        };
        if self.ran.as_ref() == Some(&key) {
            return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
        }
        if beyond.get() == 0 {
            return Ok(polish::PassOutcome::ExhaustedPast(work::Units::new(0)));
        }
        self.ran = Some(key);

        let mode = match state.value() {
            None => "feasible",
            Some(_) => "cutoff",
        };
        let span = tracing::info_span!(
            "polish",
            pass = "rescue",
            mode,
            work = tracing::field::Empty,
        );
        let outcome = span.in_scope(|| self.pass(state, steer, beyond))?;
        span.record("work", outcome.spent().get());

        Ok(outcome)
    }

    fn pass<D>(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        steer: Option<&member::Steer>,
        beyond: work::Units,
    ) -> Result<polish::PassOutcome, invariant::Error>
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        let opened = Instant::now();
        let Some((mip, acceptor, read)) = (self.build)()? else {
            return Ok(polish::PassOutcome::Completed(work::Units::new(0)));
        };
        let formed = self.config.weights.read(read);
        let mut spent = work::Units::new(0);
        if read > 0 || formed.get() > 0 {
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::read(read).add(tally::Tally::charged(formed)),
            );
            state.charge(formed);
            spent = spent.add(formed);
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(opened.elapsed()),
        );
        if self.config.net.fired() || Rescue::<A>::halted(state) {
            return Ok(polish::PassOutcome::Completed(spent));
        }
        if beyond.less(spent).get() == 0 {
            return Ok(polish::PassOutcome::ExhaustedPast(spent));
        }

        let mode_outcome = match state.value() {
            None => self.rescue_feasible(state, &mip, &acceptor, steer, beyond.less(spent))?,
            Some(_) => cutoff::Cutoff::new(self.config.weights, self.config.grain, self.config.net)
                .run(state, &mip, &acceptor, steer, beyond.less(spent))?,
        };
        let total = spent.add(mode_outcome.spent());

        Ok(match mode_outcome.is_exhausted_past() {
            true => polish::PassOutcome::ExhaustedPast(total),
            false => polish::PassOutcome::Completed(total),
        })
    }

    fn rescue_feasible<D>(
        &self,
        state: &mut state::MipState<kept::Kept<D>>,
        mip: &Arc<problem::MipProblem>,
        acceptor: &A,
        steer: Option<&member::Steer>,
        room: work::Units,
    ) -> Result<polish::PassOutcome, invariant::Error>
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        let mut spent = work::Units::new(0);
        let (problem, caps, lowering) =
            cutoff::capped_problem(mip, acceptor, state, self.config.weights)?;
        if lowering.get() > 0 {
            milp_core::space::shared::Shared::count(state, tally::Tally::charged(lowering));
            state.charge(lowering);
            spent = spent.add(lowering);
        }
        if self.config.net.fired() || Rescue::<A>::halted(state) {
            return Ok(polish::PassOutcome::Completed(spent));
        }
        if room.less(spent).get() == 0 {
            return Ok(polish::PassOutcome::ExhaustedPast(spent));
        }

        let mix = cutoff::VariableMix::of(&problem);
        let rows = Arc::new(table::Rows::new(&problem, &caps, &[]));
        let nonzeros = rows.nonzeros().max(1);
        // On huge mixed-integer models, continuous completion LP solves dominate wall time;
        // restrict full-model rescue jump on mixed models to moderate column counts.
        let allow_full_jump = mix == cutoff::VariableMix::PureInteger
            || problem.columns().len() <= Rescue::<A>::JUMP_MIXED_MAX_COLS;
        if allow_full_jump && !rows.emptied() {
            let room_entries = cutoff::entries_for(room.less(spent), self.config.weights);
            let planned_cap = nonzeros
                .saturating_mul(Rescue::<A>::JUMP_READINGS)
                .min(Rescue::<A>::JUMP_MAX_ENTRIES);
            if room_entries == 0 {
                return Ok(polish::PassOutcome::ExhaustedPast(spent));
            }
            let effective_cap = planned_cap.min(room_entries);
            let idle = nonzeros
                .saturating_mul(Rescue::<A>::JUMP_IDLE_READINGS)
                .min(planned_cap)
                .max(planned_cap / 8)
                .max(1);
            let limits = jump::Limits {
                sample: Rescue::<A>::JUMP_SAMPLE,
                idle,
                total: effective_cap,
                weight_cap: Rescue::<A>::JUMP_WEIGHT_CAP,
            };
            let seed = [
                0x5245_5343_5545_0001_u64,
                u64::from(state.level().id().get()),
                u64::try_from(state.held().len()).unwrap_or(u64::MAX),
            ];
            let took = Instant::now();
            let mut walker = jump::Jump::new(
                Arc::clone(&rows),
                heur::Id::new(Rescue::<A>::JUMP_ID),
                (limits, draw::Draw::seeded(&seed)),
                (self.config.grain, self.config.weights),
            );
            let mut pace = job::Pace::new(
                state.job(),
                control::Point::Polish,
                work::Grain::new(self.config.grain, self.config.grain),
            );
            let weights = self.config.weights;
            let net = self.config.net;
            let (found, broken, read) = walker.run_paced(|delta| {
                pace.meter(
                    tally::Tally::polished(delta)
                        .add(tally::Tally::improved(weights.polish(delta))),
                );
                pace.did() != job::Verdict::Go || net.fired()
            });
            drop(pace);
            let truncated = effective_cap < planned_cap && read >= effective_cap;
            let jump_work = self.config.weights.polish(read);
            if read > 0 || jump_work.get() > 0 {
                milp_core::space::shared::Shared::count(
                    state,
                    tally::Tally::polished(read).add(tally::Tally::improved(jump_work)),
                );
                state.charge(jump_work);
                spent = spent.add(jump_work);
            }
            milp_core::space::record::Recorder::time(
                state.domain_mut(),
                record::Span::Action(took.elapsed()),
            );
            if let Some(point) = found
                && !self.config.net.fired()
                && !Rescue::<A>::halted(state)
                && (broken == 0 || mix == cutoff::VariableMix::Mixed)
            {
                let candidate = match broken {
                    0 => candidate::Candidate::Complete(point),
                    _ => candidate::Candidate::Integral(point),
                };
                let eval_work = cutoff::submit_candidate(
                    state,
                    mip,
                    acceptor,
                    candidate,
                    self.config.grain,
                    method::Kind::Construction,
                );
                spent = spent.add(eval_work);
            }
            if truncated {
                return Ok(polish::PassOutcome::ExhaustedPast(spent));
            }
        }

        if state.value().is_some()
            || !milp_core::space::shared::Shared::open(state)
            || self.config.net.fired()
            || Rescue::<A>::halted(state)
        {
            return Ok(polish::PassOutcome::Completed(spent));
        }
        if room.less(spent).get() == 0 {
            return Ok(polish::PassOutcome::ExhaustedPast(spent));
        }

        // On mixed-integer problems with an available LP steering point, try jumping over the
        // pure-integer rows from the LP rounding before submitting for exact continuous completion.
        if mix == cutoff::VariableMix::Mixed
            && problem.columns().len() <= Rescue::<A>::PURE_MAX_COLS
            && nonzeros <= Rescue::<A>::PURE_MAX_NONZEROS
            && let Some(steer) = steer
        {
            let pure_outcome = self.jump_pure_integer(
                state,
                (mip, &problem, acceptor),
                &rows,
                steer,
                room.less(spent),
            );
            spent = spent.add(pure_outcome.spent());
            if pure_outcome.is_exhausted_past() || room.less(spent).get() == 0 {
                return Ok(polish::PassOutcome::ExhaustedPast(spent));
            }
        } else if mix == cutoff::VariableMix::PureInteger
            && !rows.emptied()
            && problem.columns().len() <= Rescue::<A>::PURE_MAX_COLS
            && nonzeros <= Rescue::<A>::PURE_MAX_NONZEROS
            && let Some(steer) = steer
        {
            for (idx, &threshold) in [0.5_f64, 0.25_f64, 0.75_f64].iter().enumerate() {
                if state.value().is_some()
                    || !milp_core::space::shared::Shared::open(state)
                    || self.config.net.fired()
                    || Rescue::<A>::halted(state)
                {
                    break;
                }
                if room.less(spent).get() == 0 {
                    return Ok(polish::PassOutcome::ExhaustedPast(spent));
                }
                let seeded_outcome = self.jump_steered_feasible(
                    state,
                    (mip, acceptor),
                    &rows,
                    steer,
                    room.less(spent),
                    (threshold, u64::try_from(idx).unwrap_or(0)),
                );
                spent = spent.add(seeded_outcome.spent());
                if seeded_outcome.is_exhausted_past() || room.less(spent).get() == 0 {
                    return Ok(polish::PassOutcome::ExhaustedPast(spent));
                }
            }
        }

        Ok(polish::PassOutcome::Completed(spent))
    }

    fn jump_steered_feasible<D>(
        &self,
        state: &mut state::MipState<kept::Kept<D>>,
        (mip, acceptor): (&problem::MipProblem, &A),
        rows: &Arc<table::Rows>,
        steer: &member::Steer,
        room: work::Units,
        (threshold, attempt): (f64, u64),
    ) -> polish::PassOutcome
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        if self.config.net.fired() || Rescue::<A>::halted(state) {
            return polish::PassOutcome::Completed(work::Units::new(0));
        }
        let nonzeros = rows.nonzeros().max(1);
        let room_entries = cutoff::entries_for(room, self.config.weights);
        let planned_cap = nonzeros
            .saturating_mul(256)
            .clamp(256_000, Rescue::<A>::JUMP_PURE_MAX_ENTRIES);
        let effective_cap = planned_cap.min(room_entries);
        if effective_cap == 0 {
            return polish::PassOutcome::ExhaustedPast(work::Units::new(0));
        }
        let bounds = rows.boxes();
        let initial = cutoff::steer_seed(bounds, steer.point(), threshold);
        let limits = jump::Limits {
            sample: Rescue::<A>::JUMP_SAMPLE,
            idle: (planned_cap / 4).max(64_000),
            total: effective_cap,
            weight_cap: Rescue::<A>::JUMP_WEIGHT_CAP,
        };
        let seed = [
            0x5245_5343_5545_0004_u64,
            u64::from(state.level().id().get()),
            u64::try_from(state.held().len())
                .unwrap_or(u64::MAX)
                .wrapping_add(attempt.wrapping_mul(31)),
        ];
        let took = Instant::now();
        let mut walker = jump::Jump::seeded(
            Arc::clone(rows),
            heur::Id::new(Rescue::<A>::JUMP_ID),
            (limits, draw::Draw::seeded(&seed)),
            (self.config.grain, self.config.weights),
            &initial,
        );
        let mut pace = job::Pace::new(
            state.job(),
            control::Point::Polish,
            work::Grain::new(self.config.grain, self.config.grain),
        );
        let weights = self.config.weights;
        let net = self.config.net;
        let (found, broken, read) = walker.run_paced(|delta| {
            pace.meter(
                tally::Tally::polished(delta).add(tally::Tally::improved(weights.polish(delta))),
            );
            pace.did() != job::Verdict::Go || net.fired()
        });
        drop(pace);
        let truncated = effective_cap < planned_cap && read >= effective_cap;
        let mut spent = self.config.weights.polish(read);
        if read > 0 || spent.get() > 0 {
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::polished(read).add(tally::Tally::improved(spent)),
            );
            state.charge(spent);
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(took.elapsed()),
        );
        if let Some(point) = found
            && broken == 0
            && !self.config.net.fired()
            && !Rescue::<A>::halted(state)
        {
            let eval_work = cutoff::submit_candidate(
                state,
                mip,
                acceptor,
                candidate::Candidate::Complete(point),
                self.config.grain,
                method::Kind::Construction,
            );
            spent = spent.add(eval_work);
        }

        match truncated {
            true => polish::PassOutcome::ExhaustedPast(spent),
            false => polish::PassOutcome::Completed(spent),
        }
    }

    fn jump_pure_integer<D>(
        &self,
        state: &mut state::MipState<kept::Kept<D>>,
        (mip, problem, acceptor): (&problem::MipProblem, &problem::MipProblem, &A),
        full_rows: &table::Rows,
        steer: &member::Steer,
        room: work::Units,
    ) -> polish::PassOutcome
    where
        D: ledger::Hook<Witness = A::Witness>,
    {
        if self.config.net.fired() || Rescue::<A>::halted(state) {
            return polish::PassOutcome::Completed(work::Units::new(0));
        }
        let bounds = full_rows.boxes();
        let Some(pure_rows) = table::Rows::with_bounds_pure_integer(problem, bounds) else {
            return polish::PassOutcome::Completed(work::Units::new(0));
        };
        let pure_nnz = pure_rows.nonzeros().max(1);
        let room_entries = cutoff::entries_for(room, self.config.weights);
        let planned_cap = pure_nnz
            .saturating_mul(256)
            .clamp(256_000, Rescue::<A>::JUMP_PURE_MAX_ENTRIES);
        let effective_cap = planned_cap.min(room_entries);
        if effective_cap == 0 {
            return polish::PassOutcome::ExhaustedPast(work::Units::new(0));
        }
        let initial = cutoff::steer_seed(bounds, steer.point(), 0.5);
        let limits = jump::Limits {
            sample: Rescue::<A>::JUMP_SAMPLE,
            idle: (planned_cap / 4).max(64_000),
            total: effective_cap,
            weight_cap: Rescue::<A>::JUMP_WEIGHT_CAP,
        };
        let seed = [
            0x5245_5343_5545_0002_u64,
            u64::from(state.level().id().get()),
            u64::try_from(state.held().len()).unwrap_or(u64::MAX),
        ];
        let took = Instant::now();
        let mut walker = jump::Jump::seeded(
            Arc::new(pure_rows),
            heur::Id::new(Rescue::<A>::JUMP_ID),
            (limits, draw::Draw::seeded(&seed)),
            (self.config.grain, self.config.weights),
            &initial,
        );
        let mut pace = job::Pace::new(
            state.job(),
            control::Point::Polish,
            work::Grain::new(self.config.grain, self.config.grain),
        );
        let weights = self.config.weights;
        let net = self.config.net;
        let (found, broken, read) = walker.run_paced(|delta| {
            pace.meter(
                tally::Tally::polished(delta).add(tally::Tally::improved(weights.polish(delta))),
            );
            pace.did() != job::Verdict::Go || net.fired()
        });
        drop(pace);
        let truncated = effective_cap < planned_cap && read >= effective_cap;
        let mut spent = self.config.weights.polish(read);
        if read > 0 || spent.get() > 0 {
            milp_core::space::shared::Shared::count(
                state,
                tally::Tally::polished(read).add(tally::Tally::improved(spent)),
            );
            state.charge(spent);
        }
        milp_core::space::record::Recorder::time(
            state.domain_mut(),
            record::Span::Action(took.elapsed()),
        );
        if let Some(point) = found
            && broken == 0
            && !self.config.net.fired()
            && !Rescue::<A>::halted(state)
        {
            spent = spent.add(cutoff::submit_candidate(
                state,
                mip,
                acceptor,
                candidate::Candidate::Integral(point),
                self.config.grain,
                method::Kind::Construction,
            ));
        }

        match truncated {
            true => polish::PassOutcome::ExhaustedPast(spent),
            false => polish::PassOutcome::Completed(spent),
        }
    }

    fn halted<D: ledger::Hook>(state: &state::MipState<kept::Kept<D>>) -> bool {
        state
            .job()
            .is_some_and(|job| job.at(control::Point::Polish) != job::Verdict::Go)
    }
}

#[derive(Clone, Copy)]
struct RescueConfig {
    weights: work::Weights,
    grain: work::Units,
    net: net::SafetyNet,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HoldKey {
    level: level::Id,
    held: Vec<hold::Hold>,
}

impl<A, D> Polish<D> for Rescue<'_, A>
where
    A: lowered::Lowered,
    D: ledger::Hook<Witness = A::Witness>,
{
    fn polish(
        &mut self,
        state: &mut state::MipState<kept::Kept<D>>,
        steer: Option<&member::Steer>,
        beyond: work::Units,
    ) -> Result<polish::PassOutcome, invariant::Error> {
        Rescue::polish(self, state, steer, beyond)
    }
}
