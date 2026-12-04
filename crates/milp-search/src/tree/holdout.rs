//! Root variable-upper-bound holdout settings and adaptive checkpoint controller.

pub(crate) mod run {
    //! Execute held-row checkpoints, scans, reholds, switches, and reload rounds while keeping dual feasibility on every intermediate root LP.

    use milp_core::control::{tally, work};
    use milp_core::invariant;
    use milp_core::lp::structure::{classified, vub_row};
    use milp_core::lp::{self, boxes, hold, objective};
    use milp_core::model::level;
    use milp_core::space::{fixing, shared};
    use milp_simplex::{basis, bound};

    use crate::node::path;
    use crate::tree::holdout::switch;
    use crate::tree::{approach, context, lowered};

    // Inputs to one held-row action during root opening.
    pub(crate) struct Act<'a> {
        pub(crate) objective: &'a objective::Objective,
        pub(crate) boxes: boxes::Boxes,
        pub(crate) fixed: usize,
        pub(crate) classified: &'a mut classified::Classified,
    }

    // Level cap and fixing count reinstalled on a rebuilt engine after a switch or rehold.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct ReinstallState {
        pub(crate) capped: Option<i128>,
        pub(crate) fixed: usize,
    }

    impl super::Holdout {
        // One step of the scan due, of about a grain, and at its end the rows it found loaded: the
        // boxes over the engine's rows after it, and its work.
        pub(crate) fn read<S, A>(
            mut self,
            lp: &mut lp::NodeLp,
            shared: &mut S,
            context: context::Context<'_, A>,
            boxes: boxes::Boxes,
        ) -> Result<(super::Holdout, boxes::Boxes, work::Units), invariant::Error>
        where
            S: shared::Shared<Witness = A::Witness>,
            A: lowered::Lowered,
        {
            let weights = context.weights();
            let Some(scan) = self.watch.scan.take() else {
                return Ok((self, boxes, work::Units::new(0)));
            };
            let (scanned, touched) =
                scan.advance(lp.formulation(), weights, context.grain().units());
            let scanning = weights.touched(touched);
            shared.count(tally::Tally::scan(touched).add(tally::Tally::opened(scanning)));
            let violated = match scanned {
                Ok(violated) => violated,
                Err(scan) => {
                    let holdout = super::Holdout {
                        watch: super::WatchState {
                            scan: Some(scan),
                            ..self.watch
                        },
                        ..self
                    };
                    return Ok((holdout, boxes, scanning));
                }
            };
            let before = lp.counters();
            let (holdout, boxes) = self.round(lp, boxes, &violated)?;
            let spent = lp.charge(weights, before);

            Ok((holdout, boxes, scanning.add(spent.work())))
        }

        // One action of the family's own: a step of the scan, the rehold, a step of reading the rows,
        // or the switch, with the boxes over the engine's rows after it, its work, and the new mark
        // the level is undone to after a rehold or a switch that rebuilt the engine.
        pub(crate) fn act<S, A>(
            mut self,
            lp: &mut lp::NodeLp,
            shared: &mut S,
            context: context::Context<'_, A>,
            input: Act<'_>,
        ) -> Result<(super::Holdout, boxes::Boxes, work::Units, Option<lp::Mark>), invariant::Error>
        where
            S: shared::Shared<Witness = A::Witness>,
            A: lowered::Lowered,
        {
            let Act {
                objective,
                boxes,
                fixed,
                classified,
            } = input;
            let weights = context.weights();
            let grain = context.grain().units();
            if self.watch.scan.is_some() {
                let (holdout, boxes, work) = self.read(lp, shared, context, boxes)?;
                return Ok((holdout, boxes, work, None));
            }
            let reinstall = ReinstallState {
                capped: self.state.capped,
                fixed,
            };
            match std::mem::replace(&mut self.stage, super::Stage::Off) {
                super::Stage::Reholding(rows) => {
                    let (boxes, work, held) =
                        Reheld::run(lp, shared, context, objective, &rows, &boxes, reinstall)?;
                    // The gate watches on: the switch may still fire at a later flat reading.
                    let holdout = super::Holdout {
                        stage: super::Stage::Watching,
                        state: super::HoldState {
                            scanned: super::Scanned::Stale,
                            reheld: super::Reheld::Yes,
                            ..self.state
                        },
                        ..self
                    };
                    Ok((holdout, boxes, work, Some(held)))
                }
                super::Stage::Detecting(detection) => {
                    let (detected, read) = detection.advance(
                        lp.formulation().problem(),
                        &boxes,
                        weights,
                        grain,
                        classified,
                    );
                    let work = weights.separation(read);
                    shared.count(tally::Tally::separation(read).add(tally::Tally::opened(work)));
                    let stage = match detected {
                        vub_row::Detected::Going(detection) => super::Stage::Detecting(detection),
                        vub_row::Detected::Done(rows) => super::Stage::Switching(rows),
                    };
                    Ok((super::Holdout { stage, ..self }, boxes, work, None))
                }
                super::Stage::Switching(rows) => {
                    let Some(out) = switch::Choice::new(self.settings).out(lp, &rows) else {
                        let holdout = super::Holdout {
                            stage: super::Stage::Off,
                            ..self
                        };
                        return Ok((holdout, boxes, work::Units::new(0), None));
                    };
                    let (boxes, work, held) = switch::Switch::run(
                        lp,
                        shared,
                        context,
                        switch::SwitchRequest {
                            objective,
                            rows: &rows,
                            out: &out,
                            boxes: &boxes,
                            reinstall,
                            hold: self.settings.hold,
                        },
                    )?;
                    // Only a switch the gate's readings chose watches its next checkpoint.
                    let fallback = match self.settings.gate {
                        super::Gate::Progress => {
                            Some(self.watch.readings.next(self.settings.fallback))
                        }
                        super::Gate::Bare | super::Gate::Off => None,
                    };
                    let holdout = super::Holdout {
                        stage: super::Stage::Holding,
                        state: super::HoldState {
                            vub_rows: super::Count::new(rows.count()),
                            ..self.state
                        },
                        watch: super::WatchState {
                            fallback,
                            ..self.watch
                        },
                        ..self
                    };
                    Ok((holdout, boxes, work, held))
                }
                stage @ (super::Stage::Off
                | super::Stage::Watching
                | super::Stage::Holding
                | super::Stage::Restoring) => Ok((
                    super::Holdout { stage, ..self },
                    boxes,
                    work::Units::new(0),
                    None,
                )),
            }
        }

        pub(super) fn watched(
            self,
            lp: &lp::NodeLp,
            work: work::Units,
            reached: Option<i128>,
        ) -> (super::Holdout, u64) {
            let (readings, fire) = self.watch.readings.chunked(work, reached);
            let watch = super::WatchState {
                readings,
                ..self.watch
            };
            if !fire {
                return (super::Holdout { watch, ..self }, 0);
            }
            if self.state.reheld == super::Reheld::No
                && let Some(rows) = super::Holdout::reholding(self.settings, lp)
            {
                let holdout = super::Holdout {
                    stage: super::Stage::Reholding(rows),
                    watch,
                    ..self
                };
                return (holdout, 0);
            }
            let (going, read) = switch::Choice::new(self.settings).fired(lp);
            let stage = match going {
                true => super::Stage::Detecting(vub_row::Detection::default()),
                false => super::Stage::Off,
            };

            (
                super::Holdout {
                    stage,
                    watch,
                    ..self
                },
                read,
            )
        }

        pub(super) fn held(
            self,
            lp: &lp::NodeLp,
            work: work::Units,
            reached: Option<i128>,
        ) -> (super::Holdout, u64) {
            let Some(fallback) = self.watch.fallback else {
                return (self, 0);
            };
            let (readings, stage, fallback, read) =
                fallback.read(self.watch.readings, lp, work, reached);

            (
                super::Holdout {
                    stage,
                    watch: super::WatchState {
                        readings,
                        fallback: Some(fallback),
                        ..self.watch
                    },
                    ..self
                },
                read,
            )
        }

        // A scan's end.
        fn round(
            self,
            lp: &mut lp::NodeLp,
            boxes: boxes::Boxes,
            violated: &[milp_core::model::row::Id],
        ) -> Result<(super::Holdout, boxes::Boxes), invariant::Error> {
            let switched: Vec<milp_core::model::row::Id> = lp
                .formulation()
                .held_for(hold::Cause::Switch)
                .map(|held| held.row())
                .collect();
            if switched.is_empty() {
                let loaded = lp.reload(violated)?;
                tracing::debug!(target: "holdout", loaded = loaded.len(), "scanned");
                let (scanned, boxes) = match loaded.is_empty() {
                    true => (super::Scanned::Clean, boxes),
                    false => (super::Scanned::Stale, boxes.loaded(&loaded)),
                };
                return Ok((
                    super::Holdout {
                        state: super::HoldState {
                            scanned,
                            ..self.state
                        },
                        ..self
                    },
                    boxes,
                ));
            }
            let broken: Vec<milp_core::model::row::Id> = violated
                .iter()
                .copied()
                .filter(|row| switched.binary_search(row).is_ok())
                .collect();
            let round = Round::new(
                self.settings,
                self.state.vub_rows,
                self.state.rounds,
                switched.len() as u64,
                &broken,
            );
            let rounds = round.rounds();
            let (rows, stage): (Vec<milp_core::model::row::Id>, super::Stage) = match round.ends() {
                true => (
                    switched.iter().chain(violated).copied().collect(),
                    super::Stage::Off,
                ),
                false => (violated.to_vec(), super::Stage::Holding),
            };
            let loaded = lp.reload(&rows)?;

            Ok((
                super::Holdout {
                    stage,
                    state: super::HoldState {
                        rounds,
                        scanned: super::Scanned::Stale,
                        ..self.state
                    },
                    ..self
                },
                boxes.loaded(&loaded),
            ))
        }
    }

    // The basic positions of a root LP's iterate outside their ranges.
    pub(crate) struct Infeasible;

    impl Infeasible {
        const TOLERANCE: f64 = 1e-6;

        // The count, none without an iterate, with the entries read: one per row and column.
        pub(crate) fn count(lp: &lp::NodeLp) -> (Option<u64>, u64) {
            let engine = lp.engine();
            let Some(iterate) = engine.iterate() else {
                return (None, 0);
            };
            let outside = |value: f64, lower: i64, upper: i64| {
                let past = |side: i64| Infeasible::TOLERANCE * (1.0 + (side as f64).abs());
                value < lower as f64 - past(lower) || value > upper as f64 + past(upper)
            };
            let rows = lp.formulation().rows();
            let logicals = rows
                .iter()
                .filter(|row| {
                    iterate.row_status(row.id()) == Some(basis::Status::Basic)
                        && iterate
                            .activity(row.id())
                            .zip(engine.bounds(bound::Target::Row(row.id())))
                            .is_some_and(|(value, bounds)| {
                                outside(value, bounds.lower(), bounds.upper())
                            })
                })
                .count();
            let columns = iterate
                .values()
                .filter(|(column, value)| {
                    iterate.status(*column) == Some(basis::Status::Basic)
                        && engine
                            .bounds(bound::Target::Column(*column))
                            .is_some_and(|bounds| outside(*value, bounds.lower(), bounds.upper()))
                })
                .count();
            let read = (rows.len() as u64).saturating_add(u64::from(engine.model().columns()));

            (Some(logicals.saturating_add(columns) as u64), read)
        }
    }

    // Reholds build-excluded rows loaded during an earlier level by rebuilding the engine.
    pub(crate) struct Reheld;

    impl Reheld {
        pub(crate) fn run<S, A>(
            lp: &mut lp::NodeLp,
            shared: &mut S,
            context: context::Context<'_, A>,
            objective: &objective::Objective,
            rows: &[milp_core::model::row::Id],
            boxes: &boxes::Boxes,
            reinstall: ReinstallState,
        ) -> Result<(boxes::Boxes, work::Units, lp::Mark), invariant::Error>
        where
            S: shared::Shared<Witness = A::Witness>,
            A: lowered::Lowered,
        {
            let weights = context.weights();
            let level = objective.level();
            let before = lp.counters();
            let (boxes, built) = lp.rebuild(level, rows, boxes, weights)?;
            let held = Reinstall::run(lp, shared, context, level, reinstall)?;
            let spent = lp.charge(weights, before);
            let work = spent.work().add(built.setup());
            shared.count(tally::Tally::scan(built.scanned()).add(tally::Tally::opened(work)));
            tracing::debug!(target: "holdout", reheld = rows.len(), "reheld");

            Ok((boxes, work, held))
        }
    }

    // Reinstalls a level's mark, objective, cap, and shared fixings on a rebuilt engine.
    pub(crate) struct Reinstall;

    impl Reinstall {
        pub(crate) fn run<S, A>(
            lp: &mut lp::NodeLp,
            shared: &mut S,
            context: context::Context<'_, A>,
            level: level::Id,
            reinstall: ReinstallState,
        ) -> Result<lp::Mark, invariant::Error>
        where
            S: shared::Shared<Witness = A::Witness>,
            A: lowered::Lowered,
        {
            let at = || invariant::Error::new(&"search::holdout::reinstall");
            let held = lp.mark();
            let objective = lp.formulation().objective(level).ok_or_else(at)?.id();
            lp.engine_mut()
                .activate(objective)
                .map_err(|error| invariant::Error::engine(&"search::holdout::reinstall", &error))?;
            let admitted = context
                .settings()
                .propagation
                .cutoff
                .admits(lp.formulation(), level);
            if let Some(value) = reinstall.capped.filter(|_| admitted) {
                let effect = context.domain().cap(level, value)?;
                lp.cap(level, &effect)?;
            }
            let fixings = shared.fixings();
            let taken = fixing::View::new(
                fixings
                    .fixings()
                    .get(..reinstall.fixed)
                    .unwrap_or(fixings.fixings()),
            );
            let decisions = path::Decision::fixings(taken, 0, context.domain(), lp.formulation())
                .ok_or_else(at)?;
            approach::Approach::replay(lp, decisions)?;

            Ok(held)
        }
    }

    // What one round of the family decided at its scan's end.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Round {
        rounds: super::Rounds,
        ends: bool,
    }

    impl Round {
        pub(crate) fn new(
            settings: super::Settings,
            vub_rows: super::Count,
            rounds: super::Rounds,
            held: u64,
            violated: &[milp_core::model::row::Id],
        ) -> Round {
            let inside = vub_rows
                .get()
                .saturating_sub(held)
                .saturating_add(violated.len() as u64);
            let rounds = rounds.next();
            let capped = settings.rounds.is_some_and(|most| rounds >= most);
            let crowded = switch::Choice::above(inside, vub_rows.get(), settings.max_in);
            tracing::debug!(
                target: "holdout",
                round = rounds.get(),
                held,
                violated = violated.len(),
                crowded,
                "round"
            );

            Round {
                rounds,
                ends: violated.is_empty() || capped || crowded,
            }
        }

        pub(crate) fn rounds(&self) -> super::Rounds {
            self.rounds
        }

        pub(crate) fn ends(&self) -> bool {
            self.ends
        }
    }
}
pub(crate) mod scan {
    //! Scan held-out rows in grain-sized steps and track deterministic checkpoint readings at power-of-two multiples of the calibrated budget.

    use milp_core::control::{budget, work};
    use milp_core::lp::{domain, formulation, hold, map, vertex};
    use milp_core::model::column;

    use crate::tree::holdout;
    use crate::tree::holdout::switch;

    // A scan of the rows held out of the engine at an LP point, in steps.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Scan {
        vertex: vertex::Vertex,
        pinned: Option<Vec<domain::Interval>>,
        next: usize,
        violated: Vec<milp_core::model::row::Id>,
    }

    impl Scan {
        const TOLERANCE: f64 = 1e-9;

        pub(crate) fn new(vertex: vertex::Vertex) -> Scan {
            Scan {
                vertex,
                pinned: None,
                next: 0,
                violated: Vec::new(),
            }
        }

        // The scan at a node's optimum over the node's boxes.
        pub(crate) fn at(vertex: vertex::Vertex, domain: &domain::Domain, map: &map::Map) -> Scan {
            let fixed = map
                .columns()
                .all(|(id, kind)| kind == column::Integrality::Continuous || domain.settled(id));
            let pinned = (fixed || vertex.integral(map))
                .then(|| {
                    map.columns()
                        .map(|(id, kind)| {
                            let interval = domain.of(id)?;
                            Some(match kind {
                                column::Integrality::Integer if !domain.settled(id) => {
                                    let value = vertex
                                        .rounded_at(id)
                                        .clamp(interval.lower(), interval.upper());
                                    domain::Interval::new(value, value)
                                }
                                column::Integrality::Integer | column::Integrality::Continuous => {
                                    match domain.free() {
                                        false => interval,
                                        true => Scan::widened(domain.sides(id)?),
                                    }
                                }
                            })
                        })
                        .collect::<Option<Vec<_>>>()
                })
                .flatten();

            Scan {
                vertex,
                pinned,
                next: 0,
                violated: Vec::new(),
            }
        }

        // One step and the entries it touched; the rows found once every row is read.
        pub(crate) fn advance(
            self,
            formulation: &formulation::Formulation,
            weights: work::Weights,
            grain: work::Units,
        ) -> (Result<Vec<milp_core::model::row::Id>, Scan>, u64) {
            let Scan {
                vertex,
                pinned,
                next,
                mut violated,
            } = self;
            let held = formulation.held();
            let mut touched: u64 = 0;
            let mut at = next;

            while let Some(row) = held.get(at)
                && (touched == 0 || weights.touched(touched) < grain)
            {
                touched = touched.saturating_add(row.terms().len() as u64);
                let (activity, largest) =
                    row.terms()
                        .iter()
                        .fold((0.0_f64, 0.0_f64), |(activity, largest), (id, a)| {
                            let a = *a as f64;
                            (activity + a * vertex.value(*id), largest.max(a.abs()))
                        });
                let interval = row.interval();
                let slack = Scan::TOLERANCE * largest.max(1.0);
                let off = activity > interval.upper() as f64 + slack
                    || activity < interval.lower() as f64 - slack;
                if off
                    || pinned
                        .as_deref()
                        .is_some_and(|boxes| Scan::breakable(row, boxes))
                {
                    violated.push(row.row());
                }
                at = at.saturating_add(1);
            }

            match at < held.len() {
                true => (
                    Err(Scan {
                        vertex,
                        pinned,
                        next: at,
                        violated,
                    }),
                    touched,
                ),
                false => (Ok(violated), touched),
            }
        }

        // The box of these sides, each that only steers at the farthest value a box holds.
        fn widened(sides: (column::Side, column::Side)) -> domain::Interval {
            domain::Interval::new(
                sides.0.finite().unwrap_or(i64::MIN),
                sides.1.finite().unwrap_or(i64::MAX),
            )
        }

        // Whether some point of `boxes` breaks the row.
        fn breakable(row: &hold::Held, boxes: &[domain::Interval]) -> bool {
            let span = row
                .terms()
                .iter()
                .try_fold((0_i128, 0_i128), |(least, most), (id, a)| {
                    let interval = boxes.get(id.slot())?;
                    let a = i128::from(*a);
                    let low = a.checked_mul(i128::from(interval.lower()))?;
                    let high = a.checked_mul(i128::from(interval.upper()))?;
                    Some((
                        least.checked_add(low.min(high))?,
                        most.checked_add(low.max(high))?,
                    ))
                });
            let range = row.interval();

            span.is_none_or(|(least, most)| {
                most > i128::from(range.upper()) || least < i128::from(range.lower())
            })
        }
    }

    // The gate's readings of a root LP at power-of-two checkpoints of the calibrated budget.
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Readings {
        spent: work::Units,
        chunks: u64,
        read: Vec<(u64, Option<i128>)>,
        best: Option<i128>,
    }

    impl Readings {
        // A chunk's end: its work added, and every checkpoint it reached read in order.
        pub(crate) fn chunked(self, work: work::Units, reached: Option<i128>) -> (Readings, bool) {
            let from = self.read.len();
            let readings = self.read(work, reached);
            let fire = (from..readings.read.len()).any(|at| readings.flat(at));

            (readings, fire)
        }

        // A chunk's end with rows held out, read as `chunked` reads one.
        pub(crate) fn held(
            self,
            work: work::Units,
            reached: Option<i128>,
            fallback: switch::Fallback,
        ) -> (Readings, bool) {
            let from = self.read.len();
            let readings = self.read(work, reached);
            let at = fallback.get();
            let flat = (from..readings.read.len()).contains(&at) && readings.flat(at);

            (readings, flat)
        }

        // A chunk with rows held out that ended at an optimum: its work added and its bound kept.
        pub(crate) fn optimal(self, work: work::Units, bound: Option<i128>) -> Readings {
            let best = self.best.into_iter().chain(bound).max();

            Readings {
                spent: self.spent.add(work),
                best,
                ..self
            }
        }

        // Whether a chunk's end with `work` more reaches the next checkpoint.
        pub(crate) fn reaches(&self, work: work::Units) -> bool {
            Readings::checkpoint(self.read.len())
                .is_some_and(|checkpoint| self.spent.add(work) >= checkpoint)
        }

        // The reading the next checkpoint takes, watched under `stall`.
        pub(crate) fn next(&self, stall: holdout::Stall) -> switch::Fallback {
            switch::Fallback::new(self.read.len(), stall)
        }

        fn read(self, work: work::Units, reached: Option<i128>) -> Readings {
            let Readings {
                spent,
                chunks,
                mut read,
                best,
            } = self;
            let spent = spent.add(work);
            let chunks = chunks.saturating_add(1);
            let bound = reached.into_iter().chain(best).max();
            while let Some(checkpoint) = Readings::checkpoint(read.len())
                && spent >= checkpoint
            {
                read.push((chunks, bound));
            }

            Readings {
                spent,
                chunks,
                read,
                best,
            }
        }

        fn flat(&self, at: usize) -> bool {
            let half = at.checked_sub(1).and_then(|before| self.read.get(before));
            let now = self.read.get(at);

            matches!(
                (half, now),
                (Some((when, Some(was))), Some((chunk, Some(now)))) if when < chunk && now <= was
            )
        }

        fn checkpoint(at: usize) -> Option<work::Units> {
            let half = Readings::first().get();
            let shift = u32::try_from(at).ok().filter(|shift| *shift < 40)?;

            Some(work::Units::new(half.checked_shl(shift)?))
        }

        fn first() -> work::Units {
            #[cfg(feature = "testing")]
            if let Some(first) = holdout::First::get() {
                return first;
            }
            work::Units::new(budget::Budget::CALIBRATED.units().get() / 2)
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use milp_core::control::{budget, work};
        use milp_core::lp::{domain, formulation, vertex};
        use milp_core::model::column as core_column;
        use milp_core::model::row as core_row;
        use milp_core::model::{builder, level};
        use milp_simplex::{column, row};

        use crate::tree::holdout;
        use crate::tree::holdout::{scan, switch};

        const SCALE: i64 = 1 << 40;

        fn half() -> work::Units {
            work::Units::new(budget::Budget::CALIBRATED.units().get() / 2)
        }

        fn calibrated() -> work::Units {
            budget::Budget::CALIBRATED.units()
        }

        fn fired() -> (scan::Readings, switch::Fallback) {
            let (readings, fire) = scan::Readings::default().chunked(half(), Some(5));
            assert!(!fire);
            let (readings, fire) = readings.chunked(half(), Some(5));
            assert!(fire);
            let fallback = readings.next(holdout::Stall::Bound);
            assert_eq!(fallback.get(), 2);

            (readings, fallback)
        }

        #[test]
        fn the_gate_fires_only_at_a_flat_reading_past_the_calibrated_budget() {
            let (readings, fire) = scan::Readings::default().chunked(half(), Some(5));
            assert!(!fire);
            let (readings, fire) = readings.chunked(half(), Some(6));
            assert!(!fire);
            let (readings, fire) = readings.chunked(calibrated(), Some(6));
            assert!(fire);
            let (_, fire) = readings.chunked(work::Units::new(1), Some(6));
            assert!(!fire);

            let (_, fire) = scan::Readings::default().chunked(calibrated(), Some(5));
            assert!(!fire);
        }

        #[test]
        fn a_switched_lp_falls_back_at_the_next_checkpoint_when_its_bound_is_flat() {
            let (readings, fallback) = fired();
            let (readings, flat) =
                readings.held(calibrated().less(work::Units::new(1)), Some(5), fallback);
            assert!(!flat);
            let (_, flat) = readings.held(work::Units::new(1), Some(5), fallback);
            assert!(flat);

            let (readings, fallback) = fired();
            let thrice = calibrated().add(calibrated()).add(calibrated());
            let (_, flat) = readings.held(thrice, Some(5), fallback);
            assert!(flat);
        }

        #[test]
        fn a_rise_since_the_switch_keeps_the_rows_held() {
            let (readings, fallback) = fired();
            let (_, flat) = readings.held(calibrated(), Some(6), fallback);
            assert!(!flat);

            let (readings, fallback) = fired();
            let readings = readings.optimal(calibrated(), Some(6));
            let (_, flat) = readings.held(work::Units::new(0), Some(5), fallback);
            assert!(!flat);
        }

        #[test]
        fn only_the_watched_checkpoint_falls_back() {
            let (readings, fallback) = fired();
            let (readings, flat) = readings.held(calibrated(), Some(6), fallback);
            assert!(!flat);
            let (_, flat) = readings.held(calibrated().add(calibrated()), Some(6), fallback);
            assert!(!flat);
        }

        #[test]
        fn a_chunk_reaches_the_next_checkpoint_exactly_when_its_end_takes_a_reading() {
            let mut readings = scan::Readings::default();
            let mut draw = 0x6a09_e667_f3bc_c908_u64;
            let mut taken = 0;
            for step in 0..4_000_i128 {
                draw ^= draw << 13;
                draw ^= draw >> 7;
                draw ^= draw << 17;
                let work = work::Units::new(draw % half().get().saturating_mul(2));
                let reaches = readings.reaches(work);
                let before = readings.read.len();
                let (next, _) = readings.chunked(work, Some(step));
                readings = next;

                assert_eq!(reaches, readings.read.len() > before, "{step}");
                taken += usize::from(reaches);
            }
            assert!(taken >= 12, "{taken}");
        }

        fn ruled(kind: core_column::Integrality) -> formulation::Formulation {
            let mut built = builder::Builder::new();
            let literal = built
                .column(
                    column::Bounds::new(0, 1).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
            let forced = built
                .column(column::Bounds::new(0, SCALE).unwrap(), kind)
                .unwrap();
            let row = built
                .row(
                    vec![(forced, 1), (literal, SCALE)],
                    row::Range::AtMost(SCALE),
                    core_row::Origin::Model(core_row::Tag::new(0)),
                )
                .unwrap();
            built.indicator(literal, forced, row).unwrap();
            let objective = built.objective(vec![(forced, -1), (literal, -1)]).unwrap();
            built
                .level(level::Level::new(
                    objective,
                    0,
                    Some(1),
                    level::Rule::Exact,
                    None,
                    level::Position::Last,
                ))
                .unwrap();

            formulation::Formulation::holding(Arc::new(built.build()), &[row]).unwrap()
        }

        fn found(scan: scan::Scan, formulation: &formulation::Formulation) -> Vec<core_row::Id> {
            let (rows, _) = scan.advance(
                formulation,
                work::Weights::default(),
                work::Units::new(u64::MAX),
            );

            rows.unwrap()
        }

        fn boxes(literal: (i64, i64), forced: (i64, i64)) -> domain::Domain {
            domain::Domain::new(vec![
                domain::Interval::new(literal.0, literal.1),
                domain::Interval::new(forced.0, forced.1),
            ])
        }

        #[test]
        fn a_break_under_the_float_tests_slack_is_found_exactly_at_an_integral_point() {
            let formulation = ruled(core_column::Integrality::Integer);
            let map = formulation.map();
            let open = boxes((0, 1), (0, SCALE));
            let broken = vertex::Vertex::new(vec![1.0, 500.0]);
            let kept = vertex::Vertex::new(vec![0.0, 500.0]);
            let fractional = vertex::Vertex::new(vec![0.5, 500.0]);
            let row = vec![core_row::Id::new(0)];

            assert_eq!(formulation.held().len(), 1);
            assert!(found(scan::Scan::new(broken.clone()), &formulation).is_empty());
            assert_eq!(found(scan::Scan::at(broken, &open, map), &formulation), row);
            assert!(found(scan::Scan::at(kept, &open, map), &formulation).is_empty());
            assert!(found(scan::Scan::at(fractional, &open, map), &formulation).is_empty());
        }

        #[test]
        fn a_continuous_column_is_read_over_its_box() {
            let formulation = ruled(core_column::Integrality::Continuous);
            let map = formulation.map();
            let at_one = vertex::Vertex::new(vec![1.0, 0.0]);
            let row = vec![core_row::Id::new(0)];

            assert_eq!(
                found(
                    scan::Scan::at(at_one.clone(), &boxes((0, 1), (0, SCALE)), map),
                    &formulation
                ),
                row
            );
            assert!(
                found(
                    scan::Scan::at(at_one.clone(), &boxes((0, 1), (0, 0)), map),
                    &formulation
                )
                .is_empty()
            );
            assert_eq!(
                found(
                    scan::Scan::at(
                        vertex::Vertex::new(vec![0.999, 0.0]),
                        &boxes((1, 1), (0, 7)),
                        map
                    ),
                    &formulation
                ),
                row
            );
            assert!(
                found(
                    scan::Scan::at(at_one, &boxes((0, 0), (0, SCALE)), map),
                    &formulation
                )
                .is_empty()
            );
        }
    }
}
pub(crate) mod switch {
    //! Switch a flat root LP to hold out basic variable upper bound rows, choose which rows qualify, and fall back to the full LP when the next checkpoint is still flat.

    use std::collections::BTreeSet;

    use milp_core::control::{tally, work};
    use milp_core::invariant;
    use milp_core::lp::structure::vub_row;
    use milp_core::lp::{self, boxes, hold, objective};
    use milp_core::model::{ratio, row};
    use milp_core::space::shared;
    use milp_simplex::{basis, row as engine_row};

    use crate::tree::holdout::{self, run, scan};
    use crate::tree::{context, lowered};

    // Inputs to one root VUB holdout switch action.
    pub(crate) struct SwitchRequest<'a> {
        pub(crate) objective: &'a objective::Objective,
        pub(crate) rows: &'a vub_row::VubRows,
        pub(crate) out: &'a [row::Id],
        pub(crate) boxes: &'a boxes::Boxes,
        pub(crate) reinstall: run::ReinstallState,
        pub(crate) hold: holdout::Hold,
    }

    // The switch as one action of the opening.
    pub(crate) struct Switch;

    impl Switch {
        pub(crate) fn run<S, A>(
            lp: &mut lp::NodeLp,
            shared: &mut S,
            context: context::Context<'_, A>,
            request: SwitchRequest<'_>,
        ) -> Result<(boxes::Boxes, work::Units, Option<lp::Mark>), invariant::Error>
        where
            S: shared::Shared<Witness = A::Witness>,
            A: lowered::Lowered,
        {
            let weights = context.weights();
            let before = lp.counters();
            let (boxes, work, held, went) = match request.hold {
                holdout::Hold::Rebuild => {
                    let (boxes, built) = lp.switch(request.out, request.boxes, weights)?;
                    let held = run::Reinstall::run(
                        lp,
                        shared,
                        context,
                        request.objective.level(),
                        request.reinstall,
                    )?;
                    let spent = lp.charge(weights, before);
                    let work = spent.work().add(built.setup());
                    shared
                        .count(tally::Tally::scan(built.scanned()).add(tally::Tally::opened(work)));
                    (boxes, work, Some(held), request.out.len())
                }
                holdout::Hold::InPlace => {
                    let (boxes, went) = lp.hold_in_place(request.out, request.boxes)?;
                    let work = lp.charge(weights, before).work();
                    shared.count(tally::Tally::opened(work));
                    (boxes, work, None, went)
                }
            };
            tracing::debug!(
                target: "holdout",
                vub_rows = request.rows.count(),
                held = went,
                rows = request.rows.rows(),
                implied = request.rows.implied().0,
                skipped = request.rows.skipped().total(),
                "switched"
            );

            Ok((boxes, work, held))
        }
    }

    // Whether a switch is worth making and which rows it holds out, from the settings' shares, read
    // exactly as fractions.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Choice {
        settings: holdout::Settings,
    }

    impl Choice {
        pub(crate) fn new(settings: holdout::Settings) -> Choice {
            Choice { settings }
        }

        // Whether a switch the gate fired on goes on to read the rows.
        pub(crate) fn fired(&self, lp: &lp::NodeLp) -> (bool, u64) {
            let all = lp.formulation().problem().rows().len() as u64;
            let named = Choice::named(lp);
            let rows = all.saturating_sub(named.len() as u64);
            let (shaped, kept, read) = match rows >= self.settings.min_rows.get() {
                true => {
                    let (shaped, kept) = Choice::shaped(lp, &named);
                    (shaped, kept, all)
                }
                false => (0, 0, 0),
            };
            let going = shaped >= self.settings.min_rows.get()
                && !Choice::below(shaped, rows, self.settings.min_share)
                && !Choice::above(kept, shaped, self.settings.max_kept);
            tracing::debug!(target: "holdout", rows, shaped, kept, going, "fired");

            (going, read)
        }

        // The rows to hold out at the switch.
        pub(crate) fn out(&self, lp: &lp::NodeLp, rows: &vub_row::VubRows) -> Option<Vec<row::Id>> {
            let count = rows.count();
            let whole = rows.rows().saturating_sub(Choice::named(lp).len() as u64);
            let eligible = count >= self.settings.min_rows.get()
                && !Choice::below(count, whole, self.settings.min_share);
            if !eligible {
                tracing::debug!(target: "holdout", count, rows = whole, "too few");
                return None;
            }
            if self.settings.gate == holdout::Gate::Bare {
                return Some(rows.records().iter().map(|record| record.row()).collect());
            }
            let iterate = lp.engine().iterate()?;
            let ids = lp.formulation().ids();
            let (out, kept): (Vec<_>, Vec<_>) = rows
                .records()
                .iter()
                .map(|record| record.row())
                .partition(|row| {
                    ids.row(*row)
                        .and_then(|id| iterate.row_status(id))
                        .is_some_and(|status| status == basis::Status::Basic)
                });
            let crowded = Choice::above(kept.len() as u64, count, self.settings.max_kept);
            tracing::debug!(
                target: "holdout",
                kept = kept.len(),
                count,
                crowded,
                "kept at the switch"
            );

            (!crowded).then_some(out)
        }

        // part / whole above the ratio, exactly.
        pub(crate) fn above(part: u64, whole: u64, ratio: ratio::Ratio) -> bool {
            u128::from(part) * u128::from(ratio.denominator().get())
                > u128::from(whole) * u128::from(ratio.numerator())
        }

        // part / whole below the ratio, exactly.
        pub(crate) fn below(part: u64, whole: u64, ratio: ratio::Ratio) -> bool {
            u128::from(part) * u128::from(ratio.denominator().get())
                < u128::from(whole) * u128::from(ratio.numerator())
        }

        // The rows the problem's indicator records name, each once.
        fn named(lp: &lp::NodeLp) -> BTreeSet<row::Id> {
            lp.formulation()
                .problem()
                .indicators()
                .records()
                .iter()
                .map(|record| record.row())
                .collect()
        }

        // The model's one-sided rows of two columns that no indicator record names, and how many of
        // them the iterate has a nonbasic logical for; none without an iterate.
        fn shaped(lp: &lp::NodeLp, named: &BTreeSet<row::Id>) -> (u64, u64) {
            let Some(iterate) = lp.engine().iterate() else {
                return (0, 0);
            };
            let ids = lp.formulation().ids();

            lp.formulation()
                .problem()
                .rows()
                .iter()
                .filter(|(id, row)| {
                    !named.contains(id)
                        && row.terms().len() == 2
                        && matches!(row.origin(), row::Origin::Model(_))
                        && matches!(
                            row.range(),
                            engine_row::Range::AtMost(_) | engine_row::Range::AtLeast(_)
                        )
                })
                .fold((0, 0), |(shaped, kept), (id, _)| {
                    let nonbasic = ids
                        .row(id)
                        .and_then(|engine| iterate.row_status(engine))
                        .is_some_and(|status| status != basis::Status::Basic);
                    (
                        shaped.saturating_add(1),
                        kept.saturating_add(u64::from(nonbasic)),
                    )
                })
        }
    }

    // The checkpoint at which a switched root LP is checked for stall fallback.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Fallback {
        at: usize,
        stall: holdout::Stall,
        since: Option<u64>,
    }

    impl Fallback {
        pub(crate) fn new(at: usize, stall: holdout::Stall) -> Fallback {
            Fallback {
                at,
                stall,
                since: None,
            }
        }

        pub(crate) fn get(self) -> usize {
            self.at
        }

        pub(crate) fn read(
            self,
            readings: scan::Readings,
            lp: &lp::NodeLp,
            work: work::Units,
            reached: Option<i128>,
        ) -> (scan::Readings, holdout::Stage, Fallback, u64) {
            let (readings, flat) = readings.held(work, reached, self);
            let held = lp.formulation().held_for(hold::Cause::Switch).count();
            if held == 0 {
                return (readings, holdout::Stage::Holding, self, 0);
            }
            let (count, read) = match self.counts(flat) {
                true => run::Infeasible::count(lp),
                false => (None, 0),
            };
            let (stage, fallback) = self.after(&readings, flat, count);
            if flat {
                let was = self.since.or(count);
                let message = match stage {
                    holdout::Stage::Restoring => "fell back",
                    _ => "watched on",
                };
                tracing::debug!(target: "holdout", held, reached, was, now = count, message);
            }

            (readings, stage, fallback, read)
        }

        pub(crate) fn after(
            self,
            readings: &scan::Readings,
            flat: bool,
            count: Option<u64>,
        ) -> (holdout::Stage, Fallback) {
            let since = self.since.or(count);
            if !flat {
                return (holdout::Stage::Holding, Fallback { since, ..self });
            }
            let halved = matches!(
                (since, count),
                (Some(was), Some(now)) if was > 0 && u128::from(now) * 2 <= u128::from(was)
            );
            match halved {
                true => (
                    holdout::Stage::Holding,
                    Fallback {
                        since: count,
                        ..readings.next(self.stall)
                    },
                ),
                false => (holdout::Stage::Restoring, Fallback { since, ..self }),
            }
        }

        fn counts(self, flat: bool) -> bool {
            self.stall == holdout::Stall::Infeasibility && (self.since.is_none() || flat)
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::control::{budget, work};

        use crate::tree::holdout::{self, scan, switch};

        fn calibrated() -> work::Units {
            budget::Budget::CALIBRATED.units()
        }

        fn fired(stall: holdout::Stall) -> (scan::Readings, switch::Fallback) {
            let half = work::Units::new(calibrated().get() / 2);
            let (readings, _) = scan::Readings::default().chunked(half, Some(5));
            let (readings, fire) = readings.chunked(half, Some(5));
            assert!(fire);
            let fallback = readings.next(stall);

            (readings, fallback)
        }

        #[test]
        fn under_the_bound_a_flat_reading_falls_back_whatever_the_count() {
            let (readings, fallback) = fired(holdout::Stall::Bound);
            let (readings, flat) = readings.held(calibrated().add(calibrated()), Some(5), fallback);
            assert!(flat);

            let (stage, _) = fallback.after(&readings, flat, Some(0));
            assert_eq!(stage, holdout::Stage::Restoring);
        }

        #[test]
        fn under_the_infeasibility_each_halving_watches_the_next_checkpoint() {
            let (readings, fallback) = fired(holdout::Stall::Infeasibility);
            let (readings, flat) = readings.held(work::Units::new(1), Some(5), fallback);
            assert!(!flat);
            let (stage, fallback) = fallback.after(&readings, flat, Some(400));
            assert_eq!(stage, holdout::Stage::Holding);

            let (readings, flat) = readings.held(calibrated().add(calibrated()), Some(5), fallback);
            assert!(flat);
            let (stage, fallback) = fallback.after(&readings, flat, Some(200));
            assert_eq!(stage, holdout::Stage::Holding);
            assert_eq!(fallback.get(), 3);

            let quadruple = calibrated()
                .add(calibrated())
                .add(calibrated())
                .add(calibrated());
            let (readings, flat) = readings.held(quadruple, Some(5), fallback);
            assert!(flat);
            let (stage, _) = fallback.after(&readings, flat, Some(101));
            assert_eq!(stage, holdout::Stage::Restoring);
        }

        #[test]
        fn under_the_infeasibility_no_count_or_none_to_halve_falls_back() {
            for (first, now) in [
                (Some(400), Some(201)),
                (Some(400), None),
                (None, None),
                (Some(0), Some(0)),
            ] {
                let (readings, fallback) = fired(holdout::Stall::Infeasibility);
                let (readings, flat) = readings.held(work::Units::new(1), Some(5), fallback);
                let (_, fallback) = fallback.after(&readings, flat, first);
                let (readings, flat) =
                    readings.held(calibrated().add(calibrated()), Some(5), fallback);
                assert!(flat);

                let (stage, _) = fallback.after(&readings, flat, now);
                assert_eq!(stage, holdout::Stage::Restoring, "{first:?} then {now:?}");
            }
        }

        #[test]
        fn a_rise_holds_under_either_rule() {
            for stall in [holdout::Stall::Bound, holdout::Stall::Infeasibility] {
                let (readings, fallback) = fired(stall);
                let (readings, flat) =
                    readings.held(calibrated().add(calibrated()), Some(6), fallback);
                assert!(!flat);

                let (stage, _) = fallback.after(&readings, flat, Some(1_000));
                assert_eq!(stage, holdout::Stage::Holding, "{stall:?}");
            }
        }
    }
}

#[cfg(feature = "testing")]
use std::cell::Cell;

use milp_core::control::work;
use milp_core::invariant;
use milp_core::lp::structure::vub_row;
use milp_core::lp::{self, boxes, hold, vertex};
use milp_core::model::ratio;

/// Settings controlling the root variable-upper-bound (VUB) holdout family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Gate deciding whether and when a level's root LP switches to holding out VUB rows.
    pub gate: Gate,
    /// Minimum VUB row count required to attempt a holdout switch.
    pub min_rows: Count,
    /// Minimum share of non-indicator problem rows that must be VUB rows to switch.
    pub min_share: ratio::Ratio,
    /// Maximum share of VUB rows permitted to remain nonbasic (kept) at the switch.
    pub max_kept: ratio::Ratio,
    /// Maximum share of VUB rows loaded back across rounds before restoring all held rows.
    pub max_in: ratio::Ratio,
    /// Optional cap on reload rounds before restoring all switch-held rows.
    pub rounds: Option<Rounds>,
    /// Policy for re-holding rows excluded at build time after an earlier level loaded them.
    pub again: Again,
    /// Stall criterion deciding when a switched root LP falls back to the full LP.
    pub fallback: Stall,
    /// Mechanism used by a switch to exclude VUB rows from the engine.
    pub hold: Hold,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            gate: Gate::Progress,
            min_rows: Count::new(1_000),
            min_share: ratio::Ratio::new(1, 2).unwrap_or(ratio::Ratio::ZERO),
            max_kept: ratio::Ratio::new(1, 20).unwrap_or(ratio::Ratio::ZERO),
            max_in: ratio::Ratio::new(1, 10).unwrap_or(ratio::Ratio::ZERO),
            rounds: None,
            again: Again::Flat,
            fallback: Stall::Infeasibility,
            hold: Hold::Rebuild,
        }
    }
}

/// Policy for re-holding build-excluded rows loaded during an earlier lexicographic level.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Again {
    /// Leave previously loaded build-excluded rows in the engine.
    Off,
    /// Re-hold all loaded build-excluded rows when a new level begins.
    Level,
    /// Re-hold loaded build-excluded rows on the first flat checkpoint in place of a VUB switch.
    Flat,
}

/// Row count used for VUB thresholds and observed VUB totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Count(u64);

impl Count {
    /// Creates a row count from `value`.
    pub const fn new(value: u64) -> Count {
        Count(value)
    }

    /// Returns the raw row count.
    pub fn get(self) -> u64 {
        self.0
    }
}

/// Gate controlling when a level's root LP switches to holding out VUB rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gate {
    /// Never hold out VUB rows.
    Off,
    /// Switch once an unfinished root LP shows a flat bound across doubling work checkpoints.
    Progress,
    /// Switch before the first root LP chunk with every VUB row held out (used in tests).
    Bare,
}

/// Mechanism used by a switch to exclude VUB rows from the root LP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Hold {
    /// Rebuild the LP engine without the held rows and reinstall level state.
    #[default]
    Rebuild,
    /// Deactivate the held rows in place inside the existing LP engine.
    InPlace,
}

/// Count of holdout reload rounds run at a level root (or a cap on them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rounds(u32);

impl Rounds {
    /// Creates a round count from `value`.
    pub const fn new(value: u32) -> Rounds {
        Rounds(value)
    }

    /// Returns the raw round count.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns this round count incremented by one, saturating at `u32::MAX`.
    pub fn next(self) -> Rounds {
        Rounds(self.0.saturating_add(1))
    }
}

/// Criterion deciding when a switched root LP falls back to restoring all held rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stall {
    /// Fall back at the watched checkpoint if the proven bound did not increase.
    Bound,
    /// Fall back at a flat checkpoint only when infeasible basic positions failed to halve.
    Infeasibility,
}

#[cfg(feature = "testing")]
thread_local! {
    static FIRST: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Thread-local test hook overriding the holdout gate's first work checkpoint.
#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub struct First;

#[cfg(feature = "testing")]
impl First {
    /// Overrides the first checkpoint for the current thread (`None` restores the calibrated default).
    pub fn set(units: Option<work::Units>) {
        FIRST.with(|first| first.set(units.map(work::Units::get)));
    }

    pub(crate) fn get() -> Option<work::Units> {
        FIRST
            .with(Cell::get)
            .map(|units| work::Units::new(units.max(1)))
    }
}

// The held-out row family at one level's root.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Holdout {
    pub(super) settings: Settings,
    pub(super) stage: Stage,
    pub(super) state: HoldState,
    pub(super) watch: WatchState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HoldState {
    pub(super) vub_rows: Count,
    pub(super) rounds: Rounds,
    pub(super) capped: Option<i128>,
    pub(super) scanned: Scanned,
    pub(super) reheld: Reheld,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct WatchState {
    pub(super) readings: scan::Readings,
    pub(super) fallback: Option<switch::Fallback>,
    pub(super) scan: Option<scan::Scan>,
}

impl Holdout {
    pub(crate) fn new(
        settings: Settings,
        lp: &lp::NodeLp,
        vub_rows: Count,
        capped: Option<i128>,
    ) -> Holdout {
        let carried = Carried::of(lp);
        if carried == Carried::Held {
            tracing::debug!(target: "holdout", vub_rows = vub_rows.get(), "carried");
        }
        let stage = match (carried, settings.gate) {
            (Carried::Held, _) => Stage::Holding,
            (Carried::Full, Gate::Progress) => Stage::Watching,
            (Carried::Full, Gate::Bare) => match Holdout::reholding(settings, lp) {
                Some(rows) => Stage::Reholding(rows),
                None => Stage::Detecting(vub_row::Detection::default()),
            },
            (Carried::Full, Gate::Off) => Stage::Off,
        };

        Holdout {
            settings,
            stage,
            state: HoldState {
                vub_rows,
                rounds: Rounds::default(),
                capped,
                scanned: Scanned::Stale,
                reheld: Reheld::No,
            },
            watch: WatchState {
                readings: scan::Readings::default(),
                fallback: None,
                scan: None,
            },
        }
    }

    pub(crate) fn vub_rows(&self) -> Count {
        self.state.vub_rows
    }

    pub(crate) fn falls_back(&self) -> bool {
        self.stage == Stage::Restoring
    }

    pub(crate) fn due(&self) -> bool {
        self.watch.scan.is_some()
            || matches!(
                self.stage,
                Stage::Reholding(_) | Stage::Detecting(_) | Stage::Switching(_)
            )
    }

    pub(crate) fn moved(self) -> Holdout {
        Holdout {
            state: HoldState {
                scanned: Scanned::Stale,
                ..self.state
            },
            ..self
        }
    }

    pub(crate) fn unfinished(
        self,
        lp: &lp::NodeLp,
        work: work::Units,
        reached: Option<i128>,
    ) -> (Holdout, u64) {
        let holdout = self.moved();
        match holdout.stage {
            Stage::Watching => holdout.watched(lp, work, reached),
            Stage::Holding => holdout.held(lp, work, reached),
            Stage::Off
            | Stage::Reholding(_)
            | Stage::Detecting(_)
            | Stage::Switching(_)
            | Stage::Restoring => (holdout, 0),
        }
    }

    pub(crate) fn reads(&self, work: work::Units) -> bool {
        let reading = match self.stage {
            Stage::Watching => true,
            Stage::Holding => self.watch.fallback.is_some(),
            Stage::Off
            | Stage::Reholding(_)
            | Stage::Detecting(_)
            | Stage::Switching(_)
            | Stage::Restoring => false,
        };

        reading && self.watch.readings.reaches(work)
    }

    pub(crate) fn scans(&self, lp: &lp::NodeLp, pivots: u64) -> bool {
        let read = self.state.scanned == Scanned::Clean && pivots == 0;

        !lp.formulation().held().is_empty() && !read
    }

    pub(crate) fn optimal(
        self,
        vertex: &vertex::Vertex,
        work: work::Units,
        bound: Option<i128>,
    ) -> Holdout {
        Holdout {
            state: HoldState {
                scanned: Scanned::Stale,
                ..self.state
            },
            watch: WatchState {
                scan: Some(scan::Scan::new(vertex.clone())),
                readings: self.watch.readings.optimal(work, bound),
                ..self.watch
            },
            ..self
        }
    }

    pub(crate) fn restore(
        self,
        lp: &mut lp::NodeLp,
        boxes: boxes::Boxes,
    ) -> Result<(Holdout, boxes::Boxes), invariant::Error> {
        let loaded = lp.reload_switched()?;
        let boxes = match loaded.is_empty() {
            true => boxes,
            false => boxes.loaded(&loaded),
        };

        Ok((
            Holdout {
                stage: Stage::Off,
                state: HoldState {
                    scanned: Scanned::Stale,
                    ..self.state
                },
                ..self
            },
            boxes,
        ))
    }

    pub(crate) fn clean(&self) -> bool {
        self.watch.scan.is_none() && self.state.scanned == Scanned::Clean
    }

    pub(super) fn reholding(
        settings: Settings,
        lp: &lp::NodeLp,
    ) -> Option<Vec<milp_core::model::row::Id>> {
        if settings.again != Again::Flat {
            return None;
        }
        let rows = lp.formulation().loaded_born();

        (!rows.is_empty()).then_some(rows)
    }
}

// Whether a level's root starts with rows the last level's switch left held out, or from the LP
// as it was built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Carried {
    Held,
    Full,
}

impl Carried {
    pub(crate) fn of(lp: &lp::NodeLp) -> Carried {
        match lp
            .formulation()
            .held_for(hold::Cause::Switch)
            .next()
            .is_none()
        {
            true => Carried::Full,
            false => Carried::Held,
        }
    }
}

// Whether a level's root has held its loaded rows out again.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Reheld {
    No,
    Yes,
}

// Whether the root LP stands at a point a scan read and found to break no held row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Scanned {
    Stale,
    Clean,
}

// Where the family stands at a level's root.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Stage {
    Off,
    Watching,
    Reholding(Vec<milp_core::model::row::Id>),
    Detecting(vub_row::Detection),
    Switching(vub_row::VubRows),
    Holding,
    Restoring,
}
