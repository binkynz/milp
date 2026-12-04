//! Work-sized chunked LP solves and dual-bound raising.

#[cfg(feature = "testing")]
use std::cell::Cell;

use milp_simplex::{bound, certificate, outcome, solve};

use crate::certificate as core_certificate;
use crate::certificate::proof;
use crate::control::{job, tally, work};
use crate::invariant;
use crate::lp::{
    self, accounting, change, domain, objective, pivots as lp_pivots, reduced_cost, stating, vertex,
};
#[cfg(feature = "testing")]
use crate::lp::{fault, record};
use crate::space::shared;

/// Parameters for one [`Chunk::solve`] call.
#[derive(Clone, Copy, Debug)]
pub struct Call<'a> {
    /// Deterministic work weights used to price the engine call.
    pub weights: work::Weights,
    /// Target work units for this chunk.
    pub target: work::Units,
    /// Remaining pivot budget for the overall LP solve.
    pub left: u64,
    /// Whether to prove and raise an exact bound at the end of a budget-stopped chunk.
    pub asking: solve::Bound,
    /// Job pacing guard bounding the chunk to one limit grain.
    pub pace: &'a job::Pace,
}

/// Output of one [`Chunk::solve`] call.
#[derive(Clone, Debug)]
pub struct Solved {
    /// Outcome reached by this chunk.
    pub chunked: Chunked,
    /// Priced deterministic work consumed by this chunk.
    pub spent: accounting::Spent,
    /// Farkas infeasibility certificate when the LP ended infeasible.
    pub refuted: Option<Refuted>,
}

/// Adaptive pivot sizer that splits an LP solve into work-sized chunks.
///
/// Estimates work per pivot from the previous call (clamped below by `FLOOR`), respects the
/// remaining pivot budget and job pacing grain, raises every root exact dual bound onto shared
/// state, and streams root proof multipliers to the certificate sink when present.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Chunk {
    per_pivot: u64,
    priced: Option<Priced>,
}

impl Chunk {
    const FLOOR: u64 = 16;

    /// Creates a chunk sizer initialized from `lp`'s model dimensions and `weights`.
    pub fn new(lp: &lp::NodeLp, weights: work::Weights) -> Chunk {
        let model = lp.engine().model();
        let pass = u64::from(model.rows())
            .saturating_add(u64::from(model.columns()))
            .saturating_add(model.nonzeros());

        Chunk {
            per_pivot: u64::from(weights.pivot)
                .saturating_add(weights.touched(pass).get())
                .max(1),
            priced: None,
        }
    }

    /// Executes one chunked LP solve step on `lp` for `objective`, raising any root exact bound
    /// onto `shared` and updating the per-pivot cost estimate.
    ///
    /// Fails with [`invariant::Error`] if the underlying LP engine reports an invariant fault.
    pub fn solve(
        &mut self,
        lp: &mut lp::NodeLp,
        objective: &objective::Objective,
        shared: &mut impl shared::Shared,
        call: Call<'_>,
    ) -> Result<Solved, invariant::Error> {
        let (solved, _, _) = self.solve_inner(lp, objective, shared, call, None)?;
        Ok(solved)
    }

    /// Executes one chunked LP solve step on `lp` for `objective` and, when optimal and `cutoff`
    /// is provided, extracts exact reduced-cost bound tightenings valid at `cutoff`.
    ///
    /// Returns `(solved, fixings, scanned)` and fails with [`invariant::Error`] on engine faults.
    pub fn solve_fixing(
        &mut self,
        lp: &mut lp::NodeLp,
        objective: &objective::Objective,
        shared: &mut impl shared::Shared,
        call: Call<'_>,
        cutoff: Option<i64>,
    ) -> Result<(Solved, Vec<change::Change>, u64), invariant::Error> {
        self.solve_inner(lp, objective, shared, call, cutoff)
    }

    fn solve_inner(
        &mut self,
        lp: &mut lp::NodeLp,
        objective: &objective::Objective,
        shared: &mut impl shared::Shared,
        call: Call<'_>,
        cutoff: Option<i64>,
    ) -> Result<(Solved, Vec<change::Change>, u64), invariant::Error> {
        let at = &"search::chunk::solve";
        let before = lp.counters();
        let (pivots, sizing) = self.pivots(call.target, call.left, self.held(call.pace));
        // A caller that writes a proof of the level's root takes each root reading's multipliers;
        // with no sink none is read.
        let stating = lp.lineage().node().is_none() && shared.record().sink().is_some();
        let mut stated: Option<stating::Stating> = None;
        let steering = cutoff.map(|_| lp.trail().steering());
        let (formulation, engine) = lp.parts();
        let pre_domain =
            steering.and_then(|steering| domain::Domain::read(engine, formulation.map(), steering));
        let mut rc_fixings = Vec::new();
        let mut rc_scanned = 0_u64;

        // Debug and test builds keep the multipliers of each proof the chunk reached, read in the
        // version it was proved in, to check where the rows they name hold.
        let mut proof: Option<(
            certificate::Binding,
            Vec<(milp_simplex::row::Id, bound::Multiplier)>,
        )> = None;
        // A chunk that ends with no point hands its certificate on in every build, one copy per
        // such end, for a caller that learns from it.
        let mut refuted = None;
        let solved = engine
            .solve(solve::Request {
                budget: solve::Budget { pivots },
                cutoff: None,
                bound: solve::Bound::Asked,
            })
            .map_err(|error| invariant::Error::engine(at, &error));
        #[cfg(feature = "testing")]
        let solved = fault::Fault::solved(solved);
        let chunked = match solved? {
            outcome::Outcome::Unsolved(outcome::Unsolved {
                cause: outcome::Cause::Budget,
                ..
            }) if call.asking == solve::Bound::Asked => Chunked::Unfinished(None),
            outcome::Outcome::Unsolved(outcome::Unsolved {
                cause: outcome::Cause::Budget,
                ..
            }) => {
                let bound = engine
                    .bound()
                    .map_err(|error| invariant::Error::engine(at, &error))?;
                if cfg!(any(debug_assertions, feature = "testing")) && bound.is_some() {
                    proof = engine
                        .multipliers()
                        .map(|(binding, listed)| (binding, listed.to_vec()));
                }
                if stating && let Some(bound) = bound {
                    // A wide-pass list is read only where no exact list stands, and only here,
                    // with a sink present.
                    let listed = match engine.correction() {
                        Some((_, correction)) => Some(stating::Stating::exact(correction)),
                        None => match engine.wide_correction() {
                            Some((_, listing)) => Some(stating::Stating::wide(&listing)),
                            None => engine
                                .multipliers()
                                .map(|(_, listed)| stating::Stating::dyadic(listed)),
                        },
                    };
                    stated = listed.map(|listed| {
                        stating::Stating::new(
                            core_certificate::Kind::Bound,
                            bound.value(),
                            bound.binding(),
                            listed,
                        )
                    });
                }
                Chunked::Unfinished(bound)
            }
            outcome::Outcome::Optimal(view) => match view
                .safe()
                .map_err(|error| invariant::Error::engine(at, &error))?
            {
                Some(bound) => {
                    if cfg!(any(debug_assertions, feature = "testing")) {
                        proof = view
                            .safe_multipliers()
                            .map_err(|error| invariant::Error::engine(at, &error))?
                            .map(|(binding, listed)| (binding, listed.to_vec()));
                    }
                    if stating {
                        let listed = match view
                            .safe_correction()
                            .map_err(|error| invariant::Error::engine(at, &error))?
                        {
                            Some((_, correction)) => Some(stating::Stating::exact(correction)),
                            None => match view
                                .safe_wide_correction()
                                .map_err(|error| invariant::Error::engine(at, &error))?
                            {
                                Some((_, listing)) => Some(stating::Stating::wide(&listing)),
                                None => view
                                    .safe_multipliers()
                                    .map_err(|error| invariant::Error::engine(at, &error))?
                                    .map(|(_, listed)| stating::Stating::dyadic(listed)),
                            },
                        };
                        stated = listed.map(|listed| {
                            stating::Stating::new(
                                core_certificate::Kind::Bound,
                                bound.value(),
                                bound.binding(),
                                listed,
                            )
                        });
                    }
                    if let (Some(cutoff), Some(dom)) = (cutoff, pre_domain.as_ref()) {
                        let (changes, scanned) =
                            reduced_cost::fixings(&view, &bound, formulation, dom, cutoff)?;
                        rc_fixings = changes;
                        rc_scanned = scanned;
                    }
                    Chunked::Optimal {
                        vertex: vertex::Vertex::new(
                            view.values().map(|(_, value)| value).collect(),
                        ),
                        bound,
                    }
                }
                None => Chunked::Ended,
            },
            outcome::Outcome::Unsolved(_) => {
                if call.asking == solve::Bound::Each {
                    engine
                        .bound()
                        .map_err(|error| invariant::Error::engine(at, &error))?;
                }
                Chunked::Faulted
            }
            outcome::Outcome::Infeasible(farkas) => {
                refuted = Some(Refuted::new(
                    farkas.binding(),
                    farkas.multipliers().to_vec(),
                ));
                if cfg!(any(debug_assertions, feature = "testing")) {
                    proof = Some((farkas.binding(), farkas.multipliers().to_vec()));
                }
                if stating {
                    stated = Some(stating::Stating::new(
                        core_certificate::Kind::Infeasible,
                        farkas.margin(),
                        farkas.binding(),
                        stating::Stating::dyadic(farkas.multipliers()),
                    ));
                }
                Chunked::Ended
            }
            outcome::Outcome::Cutoff(_) => Chunked::Ended,
        };
        if let Some(reading) = stated.and_then(|stated| stated.reading(lp, objective))
            && let Some(sink) = shared.record().sink()
        {
            sink.read(reading);
        }
        Chunk::check(lp, proof.as_ref());
        let reached = match &chunked {
            Chunked::Unfinished(bound) => *bound,
            Chunked::Optimal { bound, .. } => Some(*bound),
            Chunked::Ended | Chunked::Faulted => None,
        };
        Chunk::raise(lp, objective, shared, reached.as_ref());
        #[cfg(feature = "testing")]
        if let Chunked::Unfinished(bound) = &chunked
            && call.asking == solve::Bound::Each
        {
            record::Record::raised(lp, objective, bound.as_ref());
        }
        let spent = lp.charge(call.weights, before);
        lp.forget();
        if let Some(piece) = sizing.piece(&spent) {
            shared.count(tally::Tally::opened(piece));
        }

        self.learn(&spent, call.pace);

        Ok((
            Solved {
                chunked,
                spent,
                refuted,
            },
            rc_fixings,
            rc_scanned,
        ))
    }

    /// Proves and raises the exact dual bound of the iterate where the last budget-stopped chunk
    /// paused, returning the bound (if still valid) and the work consumed.
    ///
    /// Fails with [`invariant::Error`] if the underlying engine reports an invariant fault.
    pub fn ask(
        &self,
        lp: &mut lp::NodeLp,
        objective: &objective::Objective,
        shared: &mut impl shared::Shared,
        weights: work::Weights,
    ) -> Result<(Option<bound::Safe>, accounting::Spent), invariant::Error> {
        let before = lp.counters();
        let (_, engine) = lp.parts();
        let bound = engine
            .bound()
            .map_err(|error| invariant::Error::engine(&"search::chunk::ask", &error))?;
        if cfg!(any(debug_assertions, feature = "testing")) && bound.is_some() {
            let proof = engine
                .multipliers()
                .map(|(binding, listed)| (binding, listed.to_vec()));
            Chunk::check(lp, proof.as_ref());
        }
        Chunk::raise(lp, objective, shared, bound.as_ref());
        #[cfg(feature = "testing")]
        record::Record::raised(lp, objective, bound.as_ref());
        let spent = lp.charge(weights, before);

        Ok((bound, spent))
    }

    /// Updates the work-per-pivot estimate and pacing price from `spent` and `pace`.
    pub fn learn(&mut self, spent: &accounting::Spent, pace: &job::Pace) {
        if let Some(per_pivot) = spent.work().get().checked_div(spent.pivots()) {
            self.per_pivot = per_pivot.max(1);
            if pace.active() {
                self.priced = Some(Priced {
                    tally: spent.stepping(),
                    pivots: spent.pivots(),
                });
            }
        }
    }

    /// Returns the maximum pivots fitting in one grain of `pace` at the last learned pivot price.
    pub fn held(&self, pace: &job::Pace) -> u64 {
        self.priced.map_or(u64::MAX, |priced| {
            pace.per_grain(priced.tally, priced.pivots)
        })
    }

    /// Returns a pivot cap aimed at `target` work, clamped to `[1, min(most, held)]`.
    pub fn within(&self, target: work::Units, most: lp_pivots::Pivots, held: u64) -> solve::Pivots {
        let targeted = target.get().checked_div(self.per_pivot).unwrap_or(0);
        let most = u64::from(most).max(1).min(held.max(1));

        solve::Pivots::new(u32::try_from(targeted.clamp(1, most)).unwrap_or(1))
    }

    /// Computes the pivot cap and [`Sizing`] reason for a chunk given `target`, `left`, and `held`.
    pub fn pivots(&self, target: work::Units, left: u64, held: u64) -> (solve::Pivots, Sizing) {
        let targeted = target.get().checked_div(self.per_pivot).unwrap_or(0);
        let left = left.max(1);
        // A solve with fewer pivots left than the floor, under a target below it, is held to the
        // floor as much as by what it has left: its chunk is no nearer the target than a floor one.
        let (sized, sizing) = if left <= targeted {
            (left, Sizing::Left)
        } else if targeted < Chunk::FLOOR {
            (left.min(Chunk::FLOOR), Sizing::Floor)
        } else {
            (targeted, Sizing::Target)
        };
        let sized = sized.min(held.max(1));

        // A test's hook may cut every chunk shorter still.
        #[cfg(feature = "testing")]
        let sized = Cap::get().map_or(sized, |cap| sized.min(cap.max(1)));

        (
            solve::Pivots::new(u32::try_from(sized).unwrap_or(u32::MAX)),
            sizing,
        )
    }

    // Every proof leans only on rows that hold at a common level with the problem's.
    fn check(
        lp: &lp::NodeLp,
        proof: Option<&(
            certificate::Binding,
            Vec<(milp_simplex::row::Id, bound::Multiplier)>,
        )>,
    ) {
        if let Some((binding, listed)) = proof {
            let proved = lp.proved(*binding, listed);
            debug_assert!(proved.is_ok(), "a proof's rows hold at a common level");
            #[cfg(feature = "testing")]
            record::Record::proved(proved.ok());
        }
    }

    // A bound reached at a node of the tree reads the node's boxes and the rows that hold below
    // it, so it holds below the node alone: only a level's root, before its tree opens, raises
    // the level's bound. A node's bound reaches the tree through the node itself.
    fn raise(
        lp: &lp::NodeLp,
        objective: &objective::Objective,
        shared: &mut impl shared::Shared,
        reached: Option<&bound::Safe>,
    ) {
        let root = lp.lineage().node().is_none();
        if let Some(raised) = reached
            .filter(|_| root)
            .and_then(|bound| objective.bound(bound))
        {
            shared.raise(proof::Proven::Bound(raised));
        }
    }
}

/// Outcome of one chunked LP solve step.
#[derive(Clone, Debug, PartialEq)]
pub enum Chunked {
    /// Stopped by its pivot cap, with the optional exact dual bound of the paused iterate.
    Unfinished(Option<bound::Safe>),
    /// Reached an LP optimum with primal [`vertex::Vertex`] and exact dual [`bound::Safe`].
    Optimal {
        /// Primal relaxation vertex at optimality.
        vertex: vertex::Vertex,
        /// Certified exact dual bound at optimality.
        bound: bound::Safe,
    },
    /// Terminated with nothing to continue (infeasible, cutoff, or unrepresentable safe bound).
    Ended,
    /// Numerical or non-budget engine stop proving nothing about the LP.
    Faulted,
}

/// Farkas infeasibility certificate captured when a chunk ends infeasible.
#[derive(Clone, Debug)]
pub struct Refuted {
    binding: certificate::Binding,
    multipliers: Vec<(milp_simplex::row::Id, bound::Multiplier)>,
}

impl Refuted {
    /// Returns the engine binding under which the certificate was proved.
    pub fn binding(&self) -> certificate::Binding {
        self.binding
    }

    /// Returns the non-zero engine-row Farkas multipliers.
    pub fn multipliers(&self) -> &[(milp_simplex::row::Id, bound::Multiplier)] {
        &self.multipliers
    }

    pub(crate) fn new(
        binding: certificate::Binding,
        multipliers: Vec<(milp_simplex::row::Id, bound::Multiplier)>,
    ) -> Refuted {
        Refuted {
            binding,
            multipliers,
        }
    }
}

/// What determined a chunk's pivot count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sizing {
    /// Sized by the work target divided by learned work per pivot.
    Target,
    /// Clamped up to the minimum chunk floor.
    Floor,
    /// Capped by the remaining pivot budget of the solve.
    Left,
}

impl Sizing {
    /// Returns the pivot-only work piece counted toward grain sizing, or `None` for floor chunks.
    pub fn piece(self, spent: &accounting::Spent) -> Option<work::Units> {
        match self {
            Sizing::Floor => None,
            Sizing::Target | Sizing::Left => Some(spent.pivoting()),
        }
    }
}

/// Thread-local test hook capping every chunk to at most a chosen number of pivots.
#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub struct Cap;

#[cfg(feature = "testing")]
impl Cap {
    /// Sets or clears the thread-local per-chunk pivot cap.
    pub fn set(pivots: Option<u64>) {
        CAP.with(|cap| cap.set(pivots));
    }

    pub(crate) fn get() -> Option<u64> {
        CAP.with(Cell::get)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Priced {
    tally: tally::Tally,
    pivots: u64,
}

#[cfg(feature = "testing")]
thread_local! {
    static CAP: Cell<Option<u64>> = const { Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use milp_simplex::counter;

    use crate::control::{self, job, tally, work};
    use crate::lp::accounting;
    use crate::lp::chunk;

    fn sized(per_pivot: u64, target: u64, left: u64) -> (u32, chunk::Sizing) {
        let chunk = chunk::Chunk {
            per_pivot,
            priced: None,
        };
        let (pivots, sizing) = chunk.pivots(
            work::Units::new(target),
            left,
            chunk.held(&job::Pace::idle()),
        );

        (pivots.get(), sizing)
    }

    #[test]
    fn a_target_of_at_least_the_floor_sizes_the_chunk() {
        assert_eq!(sized(16, 2_048, 1_000), (128, chunk::Sizing::Target));
        assert_eq!(sized(128, 2_048, 1_000), (16, chunk::Sizing::Target));
    }

    #[test]
    fn a_solve_with_no_more_left_than_the_target_takes_what_it_has_left() {
        assert_eq!(sized(16, 2_048, 128), (128, chunk::Sizing::Left));
        assert_eq!(sized(16, 2_048, 5), (5, chunk::Sizing::Left));
        assert_eq!(sized(1_000, 2_048, 2), (2, chunk::Sizing::Left));
        assert_eq!(sized(16, 2_048, 0), (1, chunk::Sizing::Left));
    }

    #[test]
    fn a_target_below_the_floor_is_held_to_the_floor_or_to_what_is_left() {
        assert_eq!(sized(1_000, 2_048, 1_000), (16, chunk::Sizing::Floor));
        assert_eq!(sized(1_000, 2_048, 5), (5, chunk::Sizing::Floor));
        assert_eq!(sized(u64::MAX, 2_048, 1_000), (16, chunk::Sizing::Floor));
    }

    #[test]
    fn a_piece_is_the_work_of_its_pivots_without_the_prologue() {
        let weights = work::Weights::default();
        let after = counter::Counters {
            pivots: 3,
            touched: counter::Touched {
                ftran: 64,
                btran: 64,
                chuzr: 64,
                recomputed: 64 * 1_000,
                ..counter::Touched::default()
            },
            ..counter::Counters::default()
        };
        let spent = accounting::Spent::between(counter::Counters::default(), after, weights, 10);
        let pivoting = 3 * u64::from(weights.pivot) + weights.touched(192).get();

        assert_eq!(spent.pivoting().get(), pivoting);
        assert!(spent.work().get() > pivoting + 900);
        assert_eq!(
            chunk::Sizing::Target.piece(&spent),
            Some(work::Units::new(pivoting))
        );
        assert_eq!(
            chunk::Sizing::Left.piece(&spent),
            Some(work::Units::new(pivoting))
        );
        assert_eq!(chunk::Sizing::Floor.piece(&spent), None);
    }

    #[test]
    fn a_call_with_no_pivots_is_a_piece_of_nothing() {
        let after = counter::Counters {
            touched: counter::Touched {
                recomputed: 64 * 20_000,
                ..counter::Touched::default()
            },
            ..counter::Counters::default()
        };
        let spent = accounting::Spent::between(
            counter::Counters::default(),
            after,
            work::Weights::default(),
            10,
        );

        assert_eq!(
            chunk::Sizing::Target.piece(&spent),
            Some(work::Units::new(0))
        );
    }

    // Under a limit the pivots one grain holds cap the chunk, even below the floor; a chunk that
    // learned no price, as under `Off`, holds every count and sizes as the schedule alone does.
    #[test]
    fn the_pivots_a_grain_holds_cap_the_chunk_and_the_floor_yields_to_them() {
        let chunk = chunk::Chunk {
            per_pivot: 1_000,
            priced: None,
        };
        let target = work::Units::new(2_048);
        let floored = chunk.pivots(target, 1_000, 3);
        assert_eq!((floored.0.get(), floored.1), (3, chunk::Sizing::Floor));
        let targeted = chunk.pivots(work::Units::new(64_000), 1_000, 5);
        assert_eq!((targeted.0.get(), targeted.1), (5, chunk::Sizing::Target));
        assert_eq!(chunk.held(&job::Pace::idle()), u64::MAX);
        let unheld = chunk.pivots(target, 1_000, chunk.held(&job::Pace::idle()));
        assert_eq!((unheld.0.get(), unheld.1), (16, chunk::Sizing::Floor));
        assert_eq!(
            chunk.within(work::Units::new(64_000), 100.into(), 7).get(),
            7
        );
        assert_eq!(
            chunk
                .within(work::Units::new(64_000), 100.into(), u64::MAX)
                .get(),
            64
        );
    }

    // Under a limit the price a chunk learns is its pivots' own counts: a call whose prologue alone
    // is many grains still holds the pivots its pivots' counts allow, so a later call is not cut to
    // one pivot and its prologue paid again for each.
    #[test]
    fn the_price_a_chunk_learns_leaves_out_its_prologue() {
        let weights = work::Weights::default();
        let after = counter::Counters {
            pivots: 4,
            touched: counter::Touched {
                ftran: 64,
                btran: 64,
                chuzr: 64,
                recomputed: 64 * 1_000_000,
                ..counter::Touched::default()
            },
            ..counter::Counters::default()
        };
        let spent = accounting::Spent::between(counter::Counters::default(), after, weights, 10);
        assert_eq!(spent.stepping(), tally::Tally::engine(4, 0, 0, 192));

        let job = job::Job::new(work::Limit::At(work::Units::new(100_000_000)), None);
        let pace = job::Pace::new(
            Some(&job),
            control::Point::RootChunk,
            work::Grain::new(work::Units::new(8_192), work::Units::new(8_192)),
        );
        let mut chunk = chunk::Chunk {
            per_pivot: 1_000,
            priced: None,
        };
        chunk.learn(&spent, &pace);
        let whole = pace.per_grain(spent.tally(), spent.pivots());
        assert_eq!(whole, 1);
        assert_eq!(
            chunk.held(&pace),
            pace.per_grain(spent.stepping(), spent.pivots())
        );
        assert!(chunk.held(&pace) > 16);

        let mut off = chunk::Chunk {
            per_pivot: 1_000,
            priced: None,
        };
        off.learn(&spent, &job::Pace::idle());
        assert_eq!(off.held(&pace), u64::MAX);
    }
}
