//! Branching candidate selection, reliability-branching scans, and probing traits.

pub mod pseudocost;
pub(crate) mod strong;

pub(crate) mod reliability {
    //! Reliability branching.
    //!
    //! # References
    //!
    //! - Tobias Achterberg, Thorsten Koch, Alexander Martin (2005). Branching rules revisited. Operations Research Letters 33(1):42-54.

    use milp_core::invariant;
    use milp_core::lp::{change, vertex};
    use milp_simplex::bound;

    use crate::branch::{self, pseudocost};
    use crate::effort;
    use crate::tree::settings;

    // Reliability branching: candidates in descending pseudocost score, ties to the smaller column;
    // a candidate whose pseudocosts are not yet reliable is strong-branched instead, until so many
    // in a row fail to improve the best score or `max_probes` candidates have been probed. A probe
    // that finds a child with no better point fixes the column to the other side; two such
    // children prune the node.
    pub struct Reliability<'r> {
        pseudocosts: &'r mut pseudocost::Pseudocosts,
        settings: settings::Settings,
        lookahead: settings::Candidates,
        max_probes: u32,
    }

    impl<'r> Reliability<'r> {
        pub fn new(
            pseudocosts: &'r mut pseudocost::Pseudocosts,
            settings: settings::Settings,
        ) -> Reliability<'r> {
            Reliability {
                pseudocosts,
                settings,
                lookahead: settings.branching.lookahead,
                max_probes: u32::MAX,
            }
        }

        pub fn from_decision(
            pseudocosts: &'r mut pseudocost::Pseudocosts,
            settings: settings::Settings,
            decision: effort::BranchDecision,
        ) -> Reliability<'r> {
            Reliability {
                pseudocosts,
                settings,
                lookahead: settings::Candidates::new(decision.lookahead),
                max_probes: decision.max_probes,
            }
        }

        pub fn finish_estimated<P: branch::Prober>(
            &self,
            scan: &mut branch::Scan<P::Kept>,
            strong: Option<&mut P>,
        ) -> Result<Option<branch::Choice>, invariant::Error> {
            while let Some((estimated, candidate)) = scan.take() {
                scan.estimated(estimated, candidate);
            }

            scan.finish(strong)
        }

        // The whole scan at once. `objective` is the node's LP objective, from which probes measure
        // their gains. Without `strong` the choice is by pseudocosts alone.
        pub fn choose<P: branch::Prober>(
            &mut self,
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
            objective: f64,
            mut strong: Option<&mut P>,
        ) -> Result<Option<branch::Choice>, invariant::Error> {
            let mut scan = self.scan(candidates, vertex);

            loop {
                match self.step(&mut scan, vertex, objective, strong.as_deref_mut())? {
                    branch::Scanned::Continuing => {}
                    branch::Scanned::Done(choice) => return Ok(choice),
                }
            }
        }

        // A scan of the candidates in descending pseudocost score, ties to the smaller column.
        pub fn scan<K>(
            &self,
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
        ) -> branch::Scan<K> {
            branch::Scan::new(self.ordered(candidates, vertex))
        }

        // Takes the scan's next candidate, probing it when `strong` is given, it is contested, its
        // pseudocosts are not yet reliable and the lookahead allows; done once a column has no child
        // with a better point or no candidate is left.
        pub fn step<P: branch::Prober>(
            &mut self,
            scan: &mut branch::Scan<P::Kept>,
            vertex: &vertex::Vertex,
            objective: f64,
            mut strong: Option<&mut P>,
        ) -> Result<branch::Scanned, invariant::Error> {
            let Some((estimated, candidate)) = scan.take() else {
                return Ok(branch::Scanned::Done(scan.finish(strong)?));
            };
            let column = candidate.column();
            let reliable = self
                .pseudocosts
                .reliable(column, self.settings.branching.reliability);
            let probe = match strong.as_deref_mut() {
                Some(strong)
                    if scan.contested()
                        && !reliable
                        && scan.fails() < self.lookahead
                        && scan.probed_count() < self.max_probes =>
                {
                    scan.record_probe();
                    Some((
                        strong.probe(column, branch::Direction::Down, candidate.below())?,
                        strong.probe(column, branch::Direction::Up, candidate.below())?,
                    ))
                }
                _ => None,
            };

            match probe {
                None => scan.estimated(estimated, candidate),
                Some((down, up)) if down.closed() && up.closed() => {
                    self.pseudocosts.record_closure(column);
                    return Ok(branch::Scanned::Done(Some(branch::Choice::Prune)));
                }
                Some((down, _)) if down.closed() => {
                    self.pseudocosts.record_closure(column);
                    scan.fix(change::Change::new(
                        column,
                        bound::Side::Lower,
                        candidate.below() + 1,
                    ));
                }
                Some((_, up)) if up.closed() => {
                    self.pseudocosts.record_closure(column);
                    scan.fix(change::Change::new(
                        column,
                        bound::Side::Upper,
                        candidate.below(),
                    ));
                }
                Some((down, up)) => {
                    let gain_down =
                        self.learn(candidate, vertex, branch::Direction::Down, &down, objective);
                    let gain_up =
                        self.learn(candidate, vertex, branch::Direction::Up, &up, objective);
                    scan.probed(
                        pseudocost::Pseudocosts::score(gain_down, gain_up),
                        candidate,
                        Reliability::kept(down),
                        Reliability::kept(up),
                    );
                }
            }

            Ok(match scan.exhausted() {
                true => branch::Scanned::Done(scan.finish(strong)?),
                false => branch::Scanned::Continuing,
            })
        }

        // The candidates with their hybrid pseudocost/conflict/fractionality scores, best first.
        fn ordered(
            &self,
            candidates: &[branch::Candidate],
            vertex: &vertex::Vertex,
        ) -> Vec<(f64, branch::Candidate)> {
            let mut scored: Vec<(f64, branch::Candidate)> = candidates
                .iter()
                .map(|candidate| {
                    let column = candidate.column();
                    let dist_down = candidate.distance(vertex, branch::Direction::Down);
                    let dist_up = candidate.distance(vertex, branch::Direction::Up);
                    let down =
                        self.pseudocosts
                            .estimate(column, branch::Direction::Down, dist_down);
                    let up = self
                        .pseudocosts
                        .estimate(column, branch::Direction::Up, dist_up);
                    (
                        self.pseudocosts.hybrid_score_with_mode(
                            column,
                            down,
                            up,
                            dist_down,
                            dist_up,
                            self.settings.branching.hybrid,
                        ),
                        *candidate,
                    )
                })
                .collect();

            scored.sort_by(|(left, first), (right, second)| {
                right
                    .total_cmp(left)
                    .then_with(|| first.column().cmp(&second.column()))
            });
            scored
        }

        // The gain a probe measured, learnt by the column's pseudocosts; an unfinished probe
        // measured nothing, and the pseudocosts estimate it instead.
        fn learn<K>(
            &mut self,
            candidate: branch::Candidate,
            vertex: &vertex::Vertex,
            direction: branch::Direction,
            probe: &branch::Probe<K>,
            objective: f64,
        ) -> f64 {
            let distance = candidate.distance(vertex, direction);

            match probe {
                branch::Probe::Solved {
                    objective: child, ..
                } => {
                    let gain = (*child - objective).max(0.0);
                    self.pseudocosts
                        .observe(candidate.column(), direction, distance, gain);
                    gain
                }
                branch::Probe::Infeasible
                | branch::Probe::Cutoff
                | branch::Probe::Empty
                | branch::Probe::Unfinished { .. } => {
                    self.pseudocosts
                        .estimate(candidate.column(), direction, distance)
                }
            }
        }

        // What a probe kept to prove its child's bound; a closed child has none to keep.
        fn kept<K>(probe: branch::Probe<K>) -> Option<K> {
            match probe {
                branch::Probe::Infeasible | branch::Probe::Cutoff | branch::Probe::Empty => None,
                branch::Probe::Solved { kept, .. } => Some(kept),
                branch::Probe::Unfinished { kept } => kept,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use milp_core::invariant;
        use milp_core::lp::column as lp_column;
        use milp_core::lp::{change, vertex};
        use milp_core::model::value;
        use milp_core::testing::columns;
        use milp_simplex::{bound as engine_bound, column};

        use crate::branch::reliability;
        use crate::branch::{self, pseudocost};
        use crate::node::bound;
        use crate::tree::settings;

        fn column(slot: u32) -> lp_column::Id {
            lp_column::Id::new(
                columns::Columns::new(column::Bounds::new(0, 3).unwrap())
                    .at(slot)
                    .unwrap(),
            )
        }

        // Answers each probe from a script, a child solved at a gain of 1 unless the script says
        // otherwise, and records what was asked.
        #[derive(Default)]
        struct Script {
            answers: Vec<((usize, branch::Direction), branch::Probe<bound::Bound>)>,
            asked: Vec<(usize, branch::Direction)>,
            evaluated: Vec<bound::Bound>,
        }

        impl Script {
            fn answer(
                mut self,
                slot: usize,
                direction: branch::Direction,
                probe: branch::Probe<bound::Bound>,
            ) -> Script {
                self.answers.push(((slot, direction), probe));
                self
            }
        }

        impl branch::Prober for Script {
            type Kept = bound::Bound;

            fn probe(
                &mut self,
                column: lp_column::Id,
                direction: branch::Direction,
                _below: i64,
            ) -> Result<branch::Probe<bound::Bound>, invariant::Error> {
                let key = (column.slot(), direction);
                self.asked.push(key);

                Ok(self
                    .answers
                    .iter()
                    .find(|(asked, _)| *asked == key)
                    .map(|(_, probe)| probe.clone())
                    .unwrap_or(solved(1.0)))
            }

            fn bound(&mut self, kept: &bound::Bound) -> Result<bound::Bound, invariant::Error> {
                self.evaluated.push(*kept);

                Ok(*kept)
            }
        }

        const OBJECTIVE: f64 = 10.0;

        fn solved(gain: f64) -> branch::Probe<bound::Bound> {
            branch::Probe::Solved {
                objective: OBJECTIVE + gain,
                kept: bound::Bound::At(value::Value::from(11)),
            }
        }

        // Three columns at 1.5, each a candidate split at 1.
        fn candidates(count: u32) -> (Vec<branch::Candidate>, vertex::Vertex) {
            (
                (0..count)
                    .map(|slot| branch::Candidate::new(column(slot), 1))
                    .collect(),
                vertex::Vertex::new(vec![1.5; count as usize]),
            )
        }

        fn choose(
            settings: settings::Settings,
            pseudocosts: &mut pseudocost::Pseudocosts,
            count: u32,
            script: &mut Script,
        ) -> Option<branch::Choice> {
            let (candidates, vertex) = candidates(count);

            reliability::Reliability::new(pseudocosts, settings)
                .choose(&candidates, &vertex, OBJECTIVE, Some(script))
                .unwrap()
        }

        #[test]
        fn a_single_candidate_is_branched_on_without_probing() {
            let mut script = Script::default();
            let chosen = choose(
                settings::Settings::default(),
                &mut pseudocost::Pseudocosts::default(),
                1,
                &mut script,
            );

            assert!(script.asked.is_empty());
            assert_eq!(
                chosen,
                Some(branch::Choice::Branch {
                    candidate: branch::Candidate::new(column(0), 1),
                    down: bound::Bound::Unknown,
                    up: bound::Bound::Unknown,
                })
            );
        }

        #[test]
        fn a_pruned_child_fixes_the_column_to_the_other_side() {
            let mut down =
                Script::default().answer(1, branch::Direction::Down, branch::Probe::Infeasible);
            let mut up =
                Script::default().answer(1, branch::Direction::Up, branch::Probe::Infeasible);
            let fresh = || pseudocost::Pseudocosts::default();

            assert_eq!(
                choose(settings::Settings::default(), &mut fresh(), 2, &mut down),
                Some(branch::Choice::Fix(vec![change::Change::new(
                    column(1),
                    engine_bound::Side::Lower,
                    2
                )]))
            );
            assert_eq!(
                choose(settings::Settings::default(), &mut fresh(), 2, &mut up),
                Some(branch::Choice::Fix(vec![change::Change::new(
                    column(1),
                    engine_bound::Side::Upper,
                    1
                )]))
            );
        }

        #[test]
        fn two_pruned_children_prune_the_node() {
            let mut script = Script::default()
                .answer(0, branch::Direction::Down, branch::Probe::Infeasible)
                .answer(0, branch::Direction::Up, branch::Probe::Infeasible);

            assert_eq!(
                choose(
                    settings::Settings::default(),
                    &mut pseudocost::Pseudocosts::default(),
                    2,
                    &mut script,
                ),
                Some(branch::Choice::Prune)
            );
        }

        #[test]
        fn probes_give_their_bounds_and_teach_the_pseudocosts() {
            let mut script = Script::default()
                .answer(1, branch::Direction::Down, solved(4.0))
                .answer(1, branch::Direction::Up, solved(2.0));
            let mut pseudocosts = pseudocost::Pseudocosts::default();
            let chosen = choose(
                settings::Settings::default(),
                &mut pseudocosts,
                2,
                &mut script,
            );

            assert_eq!(
                chosen,
                Some(branch::Choice::Branch {
                    candidate: branch::Candidate::new(column(1), 1),
                    down: bound::Bound::At(value::Value::from(11)),
                    up: bound::Bound::At(value::Value::from(11)),
                })
            );
            assert_eq!(
                pseudocosts.estimate(column(1), branch::Direction::Down, 1.0),
                8.0
            );
            assert_eq!(
                pseudocosts.estimate(column(1), branch::Direction::Up, 1.0),
                4.0
            );
        }

        // The first candidate sets the best score and the second fails to beat it, so with a lookahead
        // of one the third is not probed; the default lookahead probes it.
        #[test]
        fn probing_stops_after_the_lookahead_fails_in_a_row() {
            let script = || {
                Script::default()
                    .answer(0, branch::Direction::Down, solved(4.0))
                    .answer(0, branch::Direction::Up, solved(4.0))
            };
            let short = settings::Settings {
                branching: settings::Branching {
                    lookahead: settings::Candidates::new(1),
                    ..settings::Branching::default()
                },
                ..settings::Settings::default()
            };
            let (mut first, mut second) = (script(), script());

            choose(
                short,
                &mut pseudocost::Pseudocosts::default(),
                3,
                &mut first,
            );
            choose(
                settings::Settings::default(),
                &mut pseudocost::Pseudocosts::default(),
                3,
                &mut second,
            );

            let probed = |script: &Script| {
                let mut slots: Vec<usize> = script.asked.iter().map(|(slot, _)| *slot).collect();
                slots.dedup();
                slots
            };
            assert_eq!(probed(&first), vec![0, 1]);
            assert_eq!(probed(&second), vec![0, 1, 2]);
        }

        #[test]
        fn a_column_with_reliable_pseudocosts_is_not_probed() {
            let mut pseudocosts = pseudocost::Pseudocosts::default();
            for _ in 0..settings::Settings::default().branching.reliability.get() {
                pseudocosts.observe(column(0), branch::Direction::Down, 0.5, 1.0);
                pseudocosts.observe(column(0), branch::Direction::Up, 0.5, 1.0);
            }
            let mut script = Script::default();

            choose(
                settings::Settings::default(),
                &mut pseudocosts,
                2,
                &mut script,
            );

            assert!(
                script.asked.iter().all(|(slot, _)| *slot == 1),
                "{:?}",
                script.asked
            );
            assert_eq!(script.asked.len(), 2);
        }

        // Every candidate is probed, and only the branching's two children have the bounds their probes
        // kept evaluated.
        #[test]
        fn only_the_branching_has_its_childrens_bounds_evaluated() {
            let kept = |gain: f64, bound: i128| branch::Probe::Solved {
                objective: OBJECTIVE + gain,
                kept: bound::Bound::At(value::Value::from(bound)),
            };
            let mut script = Script::default()
                .answer(0, branch::Direction::Down, kept(1.0, 20))
                .answer(0, branch::Direction::Up, kept(1.0, 21))
                .answer(1, branch::Direction::Down, kept(4.0, 30))
                .answer(1, branch::Direction::Up, kept(2.0, 31))
                .answer(2, branch::Direction::Down, kept(0.5, 40))
                .answer(2, branch::Direction::Up, kept(0.5, 41));

            let chosen = choose(
                settings::Settings::default(),
                &mut pseudocost::Pseudocosts::default(),
                3,
                &mut script,
            );

            assert_eq!(script.asked.len(), 6);
            assert_eq!(
                chosen,
                Some(branch::Choice::Branch {
                    candidate: branch::Candidate::new(column(1), 1),
                    down: bound::Bound::At(value::Value::from(30)),
                    up: bound::Bound::At(value::Value::from(31)),
                })
            );
            assert_eq!(
                script.evaluated,
                vec![
                    bound::Bound::At(value::Value::from(30)),
                    bound::Bound::At(value::Value::from(31))
                ]
            );
        }

        #[test]
        fn unprobed_tie_break_prefers_fractional_conflict_over_column_id() {
            let mut pseudocosts = pseudocost::Pseudocosts::default();
            // Zero-gain baseline forces pure-pseudocost score(0, 0) = 1e-12 across every column.
            pseudocosts.observe(column(0), branch::Direction::Down, 1.0, 0.0);
            pseudocosts.observe(column(0), branch::Direction::Up, 1.0, 0.0);

            // Column 1 is barely fractional (0.05), column 2 is nearly 0.5 (0.45), column 3 has
            // strong conflict activity (same fractionality as column 1).
            pseudocosts.bump_conflict(column(3), 5.0);

            let candidates = vec![
                branch::Candidate::new(column(0), 0),
                branch::Candidate::new(column(1), 0),
                branch::Candidate::new(column(2), 0),
                branch::Candidate::new(column(3), 0),
            ];
            let vertex = vertex::Vertex::new(vec![0.02, 0.05, 0.45, 0.05]);
            let mut scan: branch::Scan<bound::Bound> =
                reliability::Reliability::new(&mut pseudocosts, settings::Settings::default())
                    .scan(&candidates, &vertex);

            let mut order = Vec::new();
            while let Some((_, c)) = scan.take() {
                order.push(c.column().slot());
            }
            // Conflict-hit col 3 ranks first, then balanced-fractional col 2, then col 1, then col 0.
            assert_eq!(order, vec![3, 2, 1, 0]);
        }

        #[test]
        fn closed_probe_updates_conflict_and_breaks_symmetric_ties_deterministically() {
            let mut pseudocosts = pseudocost::Pseudocosts::default();
            let mut script = Script::default()
                .answer(0, branch::Direction::Down, solved(0.0))
                .answer(0, branch::Direction::Up, solved(0.0))
                .answer(1, branch::Direction::Down, solved(0.0))
                .answer(1, branch::Direction::Up, solved(0.0))
                .answer(2, branch::Direction::Down, branch::Probe::Infeasible);
            let candidates = vec![
                branch::Candidate::new(column(0), 0),
                branch::Candidate::new(column(1), 0),
                branch::Candidate::new(column(2), 0),
            ];
            let vertex = vertex::Vertex::new(vec![0.5, 0.5, 0.5]);

            let choice =
                reliability::Reliability::new(&mut pseudocosts, settings::Settings::default())
                    .choose(&candidates, &vertex, OBJECTIVE, Some(&mut script))
                    .unwrap();
            assert!(matches!(choice, Some(branch::Choice::Fix(_))));
            assert_eq!(pseudocosts.closure_hits(column(2)), 1);

            // On an identical later zero-gain tie, closed probe col 2 breaks ahead of 0 and 1.
            let mut scan: branch::Scan<bound::Bound> =
                reliability::Reliability::new(&mut pseudocosts, settings::Settings::default())
                    .scan(&candidates, &vertex);
            assert_eq!(scan.take().unwrap().1.column().slot(), 2);
        }
    }
}

use milp_core::invariant;
use milp_core::lp::{change, column, domain, formulation, vertex};
use milp_core::model::{column as core_column, priority, ratio};

use crate::node::bound;
use crate::tree::settings;

/// Selects branching and rounding candidates over a formulation's priority classes and domains.
#[derive(Clone, Copy, Debug)]
pub struct Branching<'a> {
    formulation: &'a formulation::Formulation,
}

impl<'a> Branching<'a> {
    /// Creates a candidate selector over `formulation`.
    pub fn new(formulation: &'a formulation::Formulation) -> Branching<'a> {
        Branching { formulation }
    }

    /// Returns the fractional candidates of the highest-priority class containing one (or a
    /// violated indicator literal first), falling back to every unsettled fractional integer
    /// column when the formulation declares no ranked branching classes.
    pub fn fractional(&self, vertex: &vertex::Vertex, domain: &domain::Domain) -> Vec<Candidate> {
        let priorities = self.formulation.problem().priorities();
        if priorities.ranked().is_empty() {
            if let Some(candidate) = self.violation(vertex, domain) {
                return vec![candidate];
            }

            return self.unclassed(vertex, domain);
        }
        let before = |class: &&priority::Class| {
            priorities
                .indicators()
                .is_none_or(|indicators| **class < indicators)
        };

        priorities
            .ranked()
            .iter()
            .take_while(before)
            .map(|class| self.candidates(vertex, domain, *class))
            .find(|candidates| !candidates.is_empty())
            .or_else(|| {
                self.violation(vertex, domain)
                    .map(|candidate| vec![candidate])
            })
            .or_else(|| {
                priorities
                    .ranked()
                    .iter()
                    .skip_while(before)
                    .map(|class| self.candidates(vertex, domain, *class))
                    .find(|candidates| !candidates.is_empty())
            })
            .unwrap_or_default()
    }

    /// Returns every unsettled fractional integer column in canonical column order, each split at
    /// its floor, without restricting to a single priority class.
    pub fn fractional_integers(
        &self,
        vertex: &vertex::Vertex,
        domain: &domain::Domain,
    ) -> Vec<Candidate> {
        self.unclassed(vertex, domain)
    }

    /// Picks the next column for a rounding dive: in the first class with a fractional column (or
    /// across every unsettled fractional integer column when unclassed), the one closest to its
    /// ceiling (breaking ties by smaller column id).
    pub fn rounding(&self, vertex: &vertex::Vertex, domain: &domain::Domain) -> Option<Candidate> {
        let ranked = self.formulation.problem().priorities().ranked();
        let candidates = match ranked.is_empty() {
            true => self.unclassed(vertex, domain),
            false => ranked
                .iter()
                .map(|class| self.candidates(vertex, domain, *class))
                .find(|candidates| !candidates.is_empty())?,
        };

        candidates.into_iter().min_by(|left, right| {
            left.distance(vertex, Direction::Up)
                .total_cmp(&right.distance(vertex, Direction::Up))
                .then_with(|| left.column().cmp(&right.column()))
        })
    }

    /// Selects a branching candidate at an integral LP vertex: a violated indicator literal, or
    /// the unfixed classed integer column furthest from an integer.
    pub fn integral(&self, vertex: &vertex::Vertex, domain: &domain::Domain) -> Option<Candidate> {
        if let Some(candidate) = self.violation(vertex, domain) {
            return Some(candidate);
        }

        self.split(vertex, self.unfixed(domain))
    }

    /// Fallback branching candidate over every unfixed integer column (classed or unclassed),
    /// ensuring a node closes without a bound only once its box holds a single integer assignment.
    pub fn fallback(&self, vertex: &vertex::Vertex, domain: &domain::Domain) -> Option<Candidate> {
        self.split(vertex, self.integers(domain))
    }

    // The column furthest from an integer, ties to the smaller column, split at its rounded
    // value, or below it at the upper end of its box.
    fn split(
        &self,
        vertex: &vertex::Vertex,
        columns: impl Iterator<Item = (column::Id, domain::Interval)>,
    ) -> Option<Candidate> {
        columns
            .max_by(|(left, _), (right, _)| {
                vertex
                    .deviation(*left)
                    .total_cmp(&vertex.deviation(*right))
                    .then_with(|| right.cmp(left))
            })
            .and_then(|(id, interval)| {
                let (lower, upper) = (interval.lower(), interval.upper());
                let value = vertex.value(id).round();
                let at = match value.is_finite() && value.abs() < 9.0e15 {
                    true => (value as i64).clamp(lower, upper),
                    false => lower,
                };
                let below = match at < upper {
                    true => at,
                    false => at.checked_sub(1)?,
                };

                Some(Candidate::new(id, below))
            })
    }

    // A set indicator literal, still open, whose forced column is still positive.
    fn violation(&self, vertex: &vertex::Vertex, domain: &domain::Domain) -> Option<Candidate> {
        let map = self.formulation.map();

        self.formulation
            .problem()
            .indicators()
            .records()
            .iter()
            .filter_map(|record| {
                Some((map.column(record.literal())?, map.column(record.forced())?))
            })
            .find(|(literal, forced)| {
                domain.of(*literal).is_some()
                    && !domain.settled(*literal)
                    && vertex.value(*literal) >= 1.0 - vertex::Vertex::INTEGRALITY
                    && vertex.value(*forced) > vertex::Vertex::INTEGRALITY
            })
            .map(|(literal, _)| Candidate::new(literal, 0))
    }

    // The class's fractional columns in column order, each split at its floor.
    fn candidates(
        &self,
        vertex: &vertex::Vertex,
        domain: &domain::Domain,
        class: priority::Class,
    ) -> Vec<Candidate> {
        self.unfixed(domain)
            .filter(|(id, _)| {
                self.class(*id) == Some(class)
                    && vertex.deviation(*id) > vertex::Vertex::INTEGRALITY
            })
            .filter_map(|(id, interval)| Branching::below(vertex, id, interval))
            .collect()
    }

    // Every fractional integer column whose box is not a single value, class or not, in column
    // order, each split at its floor.
    fn unclassed(&self, vertex: &vertex::Vertex, domain: &domain::Domain) -> Vec<Candidate> {
        self.integers(domain)
            .filter(|(id, _)| vertex.deviation(*id) > vertex::Vertex::INTEGRALITY)
            .filter_map(|(id, interval)| Branching::below(vertex, id, interval))
            .collect()
    }

    // The column split at its floor, within its box; none when the box holds a single value (as
    // can happen for an unsettled steered column tightened onto its steering limit).
    fn below(
        vertex: &vertex::Vertex,
        id: column::Id,
        interval: domain::Interval,
    ) -> Option<Candidate> {
        let (lower, upper) = (interval.lower(), interval.upper());
        let max_below = upper.checked_sub(1)?;
        if lower > max_below {
            return None;
        }
        let floor = vertex.value(id).floor();
        let below = match floor.is_finite() && floor.abs() < 9.0e15 {
            true => (floor as i64).clamp(lower, max_below),
            false => lower,
        };

        Some(Candidate::new(id, below))
    }

    // Integer columns with a class whose box is not a single value, in column order.
    fn unfixed<'d>(
        &'d self,
        domain: &'d domain::Domain,
    ) -> impl Iterator<Item = (column::Id, domain::Interval)> + 'd {
        self.integers(domain)
            .filter(|(id, _)| self.class(*id).is_some())
    }

    // Integer columns whose box is not a single value, in column order.
    fn integers<'d>(
        &'d self,
        domain: &'d domain::Domain,
    ) -> impl Iterator<Item = (column::Id, domain::Interval)> + 'd {
        self.formulation
            .map()
            .columns()
            .filter(|(_, kind)| *kind == core_column::Integrality::Integer)
            .filter_map(move |(id, _)| {
                let interval = domain.of(id)?;
                (!domain.settled(id)).then_some((id, interval))
            })
    }

    fn class(&self, id: column::Id) -> Option<priority::Class> {
        self.formulation.problem().priorities().class(id.problem())
    }
}

/// Resumable reliability-branching scan over ordered branching candidates.
///
/// `K` is the deferred bound handle kept by a [`Prober`] so exact bounds are evaluated only for
/// the winning branching candidate's children.
#[derive(Clone, Debug)]
pub struct Scan<K> {
    ordered: Vec<(f64, Candidate)>,
    next: usize,
    best: Option<Scored<K>>,
    fails: settings::Candidates,
    probes: u32,
    fixes: Vec<change::Change>,
}

impl<K> Scan<K> {
    /// Creates a scan over candidates pre-sorted in descending pseudocost score order.
    pub fn new(ordered: Vec<(f64, Candidate)>) -> Scan<K> {
        Scan {
            ordered,
            next: 0,
            best: None,
            fails: settings::Candidates::default(),
            probes: 0,
            fixes: Vec::new(),
        }
    }

    /// Takes the next `(score, candidate)` pair from the scan, or `None` when exhausted.
    pub fn take(&mut self) -> Option<(f64, Candidate)> {
        let next = self.ordered.get(self.next).copied()?;
        self.next = self.next.saturating_add(1);

        Some(next)
    }

    /// Returns `true` when every candidate in this scan has been taken.
    pub fn exhausted(&self) -> bool {
        self.next >= self.ordered.len()
    }

    /// Returns `true` when more than one candidate competes (a lone candidate is never probed).
    pub fn contested(&self) -> bool {
        self.ordered.len() > 1
    }

    /// Consecutive probed candidates that failed to improve the current best score.
    pub fn fails(&self) -> settings::Candidates {
        self.fails
    }

    /// Number of candidates strong-branch probed so far in this node scan.
    pub fn probed_count(&self) -> u32 {
        self.probes
    }

    /// Records one candidate strong-branch evaluation in this node scan.
    pub fn record_probe(&mut self) {
        self.probes = self.probes.saturating_add(1);
    }

    /// Fraction of candidates in this scan whose pseudocosts are already reliable at `threshold`.
    pub fn reliability_fraction(
        &self,
        pseudocosts: &pseudocost::Pseudocosts,
        threshold: settings::Observations,
    ) -> ratio::Ratio {
        fraction_reliable(
            self.ordered.iter().map(|(_, candidate)| candidate),
            self.ordered.len(),
            pseudocosts,
            threshold,
        )
    }

    /// Fraction of `candidates` whose pseudocosts already meet `threshold`.
    pub(crate) fn candidates_reliability(
        candidates: &[Candidate],
        pseudocosts: &pseudocost::Pseudocosts,
        threshold: settings::Observations,
    ) -> ratio::Ratio {
        fraction_reliable(candidates.iter(), candidates.len(), pseudocosts, threshold)
    }

    /// Records a bound fixing discovered when one side of a probed candidate closed.
    pub fn fix(&mut self, change: change::Change) {
        self.fixes.push(change);
    }

    /// Records a candidate scored from reliable pseudocosts without probing.
    pub fn estimated(&mut self, score: f64, candidate: Candidate) {
        self.consider(Scored::new(score, candidate, None, None));
    }

    /// Records a probed candidate with its score and deferred child bounds, updating the
    /// consecutive non-improvement counter.
    pub fn probed(&mut self, score: f64, candidate: Candidate, down: Option<K>, up: Option<K>) {
        self.fails = match self.consider(Scored::new(score, candidate, down, up)) {
            true => settings::Candidates::default(),
            false => self.fails.next(),
        };
    }

    /// Concludes the scan, prioritizing discovered bound fixings over branching and evaluating
    /// deferred child bounds via `prober` only for the chosen branching candidate.
    pub fn finish<P: Prober<Kept = K>>(
        &mut self,
        prober: Option<&mut P>,
    ) -> Result<Option<Choice>, invariant::Error> {
        if !self.fixes.is_empty() {
            return Ok(Some(Choice::Fix(std::mem::take(&mut self.fixes))));
        }

        self.best
            .take()
            .map(|best| best.into_choice(prober))
            .transpose()
    }

    // Keeps the candidate when it beats the best so far.
    fn consider(&mut self, scored: Scored<K>) -> bool {
        let better = self
            .best
            .as_ref()
            .is_none_or(|best| best.beaten_by(&scored));
        if better {
            self.best = Some(scored);
        }

        better
    }
}

fn fraction_reliable<'a>(
    candidates: impl Iterator<Item = &'a Candidate>,
    len: usize,
    pseudocosts: &pseudocost::Pseudocosts,
    threshold: settings::Observations,
) -> ratio::Ratio {
    let total = u32::try_from(len).unwrap_or(u32::MAX).max(1);
    let reliable = u32::try_from(
        candidates
            .filter(|candidate| pseudocosts.reliable(candidate.column(), threshold))
            .count(),
    )
    .unwrap_or(u32::MAX)
    .min(total);

    ratio::Ratio::new(reliable, total).unwrap_or(ratio::Ratio::ZERO)
}

/// Progress outcome after advancing a [`Scan`] by one candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Scanned {
    /// Additional candidates remain to be evaluated.
    Continuing,
    /// Scan completed with an optional branching or fixing [`Choice`].
    Done(Option<Choice>),
}

/// A scored branching candidate with optional deferred child bounds from probing.
#[derive(Clone, Debug)]
pub struct Scored<K> {
    score: f64,
    candidate: Candidate,
    down: Option<K>,
    up: Option<K>,
}

impl<K> Scored<K> {
    /// Pairs `candidate` with its `score` and optional deferred child bounds `down` and `up`.
    pub fn new(score: f64, candidate: Candidate, down: Option<K>, up: Option<K>) -> Scored<K> {
        Scored {
            score,
            candidate,
            down,
            up,
        }
    }

    /// Returns `true` when `other` strictly beats `self` (higher score, breaking ties by smaller
    /// column id).
    pub fn beaten_by(&self, other: &Scored<K>) -> bool {
        other.score > self.score
            || (other.score == self.score && other.candidate.column() < self.candidate.column())
    }

    /// Converts this winning candidate into a [`Choice::Branch`], evaluating any deferred child
    /// bounds through `prober`.
    pub fn into_choice<P: Prober<Kept = K>>(
        self,
        prober: Option<&mut P>,
    ) -> Result<Choice, invariant::Error> {
        let (down, up) = match (prober, &self.down, &self.up) {
            (_, None, None) => (bound::Bound::Unknown, bound::Bound::Unknown),
            (Some(prober), down, up) => (
                down.as_ref()
                    .map_or(Ok(bound::Bound::Unknown), |kept| prober.bound(kept))?,
                up.as_ref()
                    .map_or(Ok(bound::Bound::Unknown), |kept| prober.bound(kept))?,
            ),
            (None, _, _) => return Err(invariant::Error::new(&"search::branch::scored")),
        };

        Ok(Choice::Branch {
            candidate: self.candidate,
            down,
            up,
        })
    }
}

/// An integer column split defining a down child (`x <= below`) and up child (`x >= below + 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    column: column::Id,
    below: i64,
}

impl Candidate {
    /// Creates a branching candidate on `column` split at `below` / `below + 1`.
    pub fn new(column: column::Id, below: i64) -> Candidate {
        Candidate { column, below }
    }

    /// Node LP column identifier to branch on.
    pub fn column(&self) -> column::Id {
        self.column
    }

    /// Upper bound imposed on the down child (the up child enforces `below + 1`).
    pub fn below(&self) -> i64 {
        self.below
    }

    /// Non-negative distance from `vertex`'s value to the child bound in `direction`.
    pub fn distance(&self, vertex: &vertex::Vertex, direction: Direction) -> f64 {
        let value = vertex.value(self.column);
        let below = self.below as f64;
        let distance = match direction {
            Direction::Down => value - below,
            Direction::Up => below + 1.0 - value,
        };

        if distance.is_nan() {
            distance
        } else if distance <= 0.0 {
            0.0
        } else {
            distance
        }
    }
}

/// Which child branch of an integer split is being formed or probed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Direction {
    /// Down branch enforcing `x <= floor`.
    Down,
    /// Up branch enforcing `x >= floor + 1`.
    Up,
}

/// Decision produced by reliability branching at a node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    /// Split the node on `candidate` with proved child lower bounds `down` and `up`.
    Branch {
        /// Selected integer column and split value.
        candidate: Candidate,
        /// Lower bound proved for the down child during probing.
        down: bound::Bound,
        /// Lower bound proved for the up child during probing.
        up: bound::Bound,
    },
    /// Narrow the current node with forced bounds discovered when one side of a probe closed.
    Fix(Vec<change::Change>),
    /// Prune the current node because both sides of some probed candidate closed.
    Prune,
}

/// Strong-branching probe seam used by reliability branching to evaluate candidate children.
pub trait Prober {
    /// Deferred exact-bound handle kept until the winning branching candidate is finalized.
    type Kept: Clone + std::fmt::Debug;

    /// Probes one child of `column` in `direction` at `below`, restoring the parent LP state.
    fn probe(
        &mut self,
        column: column::Id,
        direction: Direction,
        below: i64,
    ) -> Result<Probe<Self::Kept>, invariant::Error>;

    /// Evaluates a deferred child bound previously returned by [`Prober::probe`].
    fn bound(&mut self, kept: &Self::Kept) -> Result<bound::Bound, invariant::Error>;
}

/// Outcome of probing one child of a branching candidate.
#[derive(Clone, Debug, PartialEq)]
pub enum Probe<K> {
    /// Child LP proved infeasible via Farkas certificate.
    Infeasible,
    /// Child LP proved its bound exceeds the active cutoff.
    Cutoff,
    /// Branching bound crossed the column's active box without an LP solve.
    Empty,
    /// Child LP reached an optimum with floating-point `objective` and deferred exact bound `kept`.
    Solved {
        /// Floating-point optimal objective used for branching score calculation.
        objective: f64,
        /// Deferred exact bound evaluated only if this candidate is selected.
        kept: K,
    },
    /// Child LP hit its probe pivot limit with an optional deferred dual bound.
    Unfinished {
        /// Optional deferred dual bound at the stopping iterate.
        kept: Option<K>,
    },
}

impl<K> Probe<K> {
    /// Returns `true` when this probe closed the child (`Infeasible`, `Cutoff`, or `Empty`).
    pub fn closed(&self) -> bool {
        match self {
            Probe::Infeasible | Probe::Cutoff | Probe::Empty => true,
            Probe::Solved { .. } | Probe::Unfinished { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::lp::{domain, formulation, vertex};
    use milp_core::model::column as core_column;
    use milp_core::model::row as core_row;
    use milp_core::model::{builder, level, priority};
    use milp_simplex::{column, row};

    use crate::branch;

    fn finish(
        mut built: builder::Builder,
        obj_col: milp_core::model::column::Id,
    ) -> formulation::Formulation {
        let objective = built.objective(vec![(obj_col, 1)]).unwrap();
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

        formulation::Formulation::new(Arc::new(built.build())).unwrap()
    }

    // On an unclassed problem (`priorities.ranked().is_empty()`), `Branching::fractional` and
    // `Branching::rounding` automatically fall back to every unsettled fractional integer column in
    // column order.
    #[test]
    fn unclassed_fractional_and_rounding_automatically_cover_all_fractional_integers() {
        let mut built = builder::Builder::new();
        let c0 = built
            .column(
                column::Bounds::new(0, 3).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let _c1 = built
            .column(
                column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let _c2 = built
            .column(
                column::Bounds::new(0, 5).unwrap(),
                core_column::Integrality::Continuous,
            )
            .unwrap();
        let c3 = built
            .column(
                column::Bounds::new(0, 5).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let _c4 = built
            .column(
                column::Bounds::new(0, 5).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let formulation = finish(built, c0);
        assert!(formulation.problem().priorities().ranked().is_empty());

        let domain = domain::Domain::new(vec![
            domain::Interval::new(0, 3),
            domain::Interval::new(0, 1),
            domain::Interval::new(0, 5),
            domain::Interval::new(0, 5),
            domain::Interval::new(2, 2),
        ]);
        let vertex = vertex::Vertex::new(vec![1.4, 0.0, 2.5, 3.7, 2.5]);
        let selector = branch::Branching::new(&formulation);

        let id0 = formulation.column(c0).unwrap();
        let id3 = formulation.column(c3).unwrap();
        assert_eq!(
            selector.fractional(&vertex, &domain),
            vec![
                branch::Candidate::new(id0, 1),
                branch::Candidate::new(id3, 3),
            ]
        );
        // Closest to ceiling: c3 = 3.7 (dist 0.3) beats c0 = 1.4 (dist 0.6).
        assert_eq!(
            selector.rounding(&vertex, &domain),
            Some(branch::Candidate::new(id3, 3))
        );
    }

    // On a classed problem (`!priorities.ranked().is_empty()`), `Branching::fractional` and
    // `Branching::rounding` strictly follow ranked priority classes and ignore unclassed columns.
    #[test]
    fn classed_fractional_follows_priority_classes() {
        let mut built = builder::Builder::new();
        let c0 = built
            .column(
                column::Bounds::new(0, 3).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let _c1 = built
            .column(
                column::Bounds::new(0, 3).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let _c2 = built
            .column(
                column::Bounds::new(0, 3).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        built
            .priorities(
                vec![
                    Some(priority::Class::new(0)),
                    Some(priority::Class::new(1)),
                    None,
                ],
                None,
            )
            .unwrap();
        let formulation = finish(built, c0);
        assert!(!formulation.problem().priorities().ranked().is_empty());

        let domain = domain::Domain::new(vec![
            domain::Interval::new(0, 3),
            domain::Interval::new(0, 3),
            domain::Interval::new(0, 3),
        ]);
        let selector = branch::Branching::new(&formulation);

        let first_class_frac = vertex::Vertex::new(vec![1.5, 2.5, 0.5]);
        assert_eq!(
            selector.fractional(&first_class_frac, &domain),
            vec![branch::Candidate::new(formulation.column(c0).unwrap(), 1)]
        );

        let only_unclassed_frac = vertex::Vertex::new(vec![1.0, 2.0, 0.5]);
        assert_eq!(
            selector.fractional(&only_unclassed_frac, &domain),
            Vec::new()
        );
        assert_eq!(selector.rounding(&only_unclassed_frac, &domain), None);
    }

    // On an unclassed problem with an indicator record, a violated indicator literal still takes
    // precedence over unclassed fractional candidates; once no indicator is violated, `fractional`
    // returns every fractional integer column.
    #[test]
    fn violation_takes_precedence_over_unclassed_fractional_candidates() {
        let mut built = builder::Builder::new();
        let lit = built
            .column(
                column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let forced = built
            .column(
                column::Bounds::new(0, 5).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let other = built
            .column(
                column::Bounds::new(0, 5).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let row = built
            .row(
                vec![(forced, 1), (lit, 5)],
                row::Range::AtMost(5),
                core_row::Origin::Model(core_row::Tag::new(0)),
            )
            .unwrap();
        built.indicator(lit, forced, row).unwrap();
        built.priorities(vec![None, None, None], None).unwrap();
        let formulation = finish(built, other);
        assert!(formulation.problem().priorities().ranked().is_empty());

        let domain = domain::Domain::new(vec![
            domain::Interval::new(0, 1),
            domain::Interval::new(0, 5),
            domain::Interval::new(0, 5),
        ]);
        let selector = branch::Branching::new(&formulation);
        let lit_id = formulation.column(lit).unwrap();
        let forced_id = formulation.column(forced).unwrap();
        let other_id = formulation.column(other).unwrap();

        let violated = vertex::Vertex::new(vec![1.0, 2.5, 1.5]);
        assert_eq!(
            selector.fractional(&violated, &domain),
            vec![branch::Candidate::new(lit_id, 0)]
        );

        let clean = vertex::Vertex::new(vec![0.0, 2.5, 1.5]);
        assert_eq!(
            selector.fractional(&clean, &domain),
            vec![
                branch::Candidate::new(forced_id, 2),
                branch::Candidate::new(other_id, 1),
            ]
        );
    }

    // An unsettled steered column whose box collapsed to `[k, k]` (`lower == upper` while
    // `steering.upper` keeps `domain.settled` false) can sit off `k` by more than
    // `Vertex::INTEGRALITY`. Neither `fractional` nor `rounding` panics or emits an invalid split on
    // it.
    #[test]
    fn degenerate_steered_interval_is_skipped_in_unclassed_fractional_and_rounding() {
        let mut built = builder::Builder::new();
        let steered_col = built
            .column(
                column::Bounds::new(0, 5).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let open_col = built
            .column(
                column::Bounds::new(0, 5).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let formulation = finish(built, steered_col);
        let selector = branch::Branching::new(&formulation);
        let open_id = formulation.column(open_col).unwrap();

        let steered_only = domain::Domain::steered(
            vec![domain::Interval::new(3, 3), domain::Interval::new(2, 2)],
            vec![
                column::Steering {
                    lower: false,
                    upper: true,
                },
                column::Steering::NONE,
            ],
        );
        let vertex_steered_only =
            vertex::Vertex::new(vec![3.0 + 10.0 * vertex::Vertex::INTEGRALITY, 2.0]);
        assert!(
            selector
                .fractional(&vertex_steered_only, &steered_only)
                .is_empty()
        );
        assert_eq!(selector.rounding(&vertex_steered_only, &steered_only), None);

        let with_open = domain::Domain::steered(
            vec![domain::Interval::new(3, 3), domain::Interval::new(0, 5)],
            vec![
                column::Steering {
                    lower: false,
                    upper: true,
                },
                column::Steering::NONE,
            ],
        );
        let vertex_with_open =
            vertex::Vertex::new(vec![3.0 + 10.0 * vertex::Vertex::INTEGRALITY, 1.4]);
        assert_eq!(
            selector.fractional(&vertex_with_open, &with_open),
            vec![branch::Candidate::new(open_id, 1)]
        );
        assert_eq!(
            selector.rounding(&vertex_with_open, &with_open),
            Some(branch::Candidate::new(open_id, 1))
        );
    }

    // Extreme `i64::MIN` / `i64::MAX` intervals and non-finite vertex values never underflow,
    // overflow `below + 1`, or panic in `below` or `split`.
    #[test]
    fn extreme_intervals_and_non_finite_values_never_overflow_or_panic() {
        let mut built = builder::Builder::new();
        let c_min = built
            .column(
                column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let c_max = built
            .column(
                column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let c_near_max = built
            .column(
                column::Bounds::new(0, 1).unwrap(),
                core_column::Integrality::Integer,
            )
            .unwrap();
        let formulation = finish(built, c_min);
        let selector = branch::Branching::new(&formulation);
        let near_max_id = formulation.column(c_near_max).unwrap();
        let _ = c_max;

        let extreme_domain = domain::Domain::steered(
            vec![
                domain::Interval::new(i64::MIN, i64::MIN),
                domain::Interval::new(i64::MAX, i64::MAX),
                domain::Interval::new(i64::MAX - 1, i64::MAX),
            ],
            vec![
                column::Steering {
                    lower: false,
                    upper: true,
                },
                column::Steering {
                    lower: true,
                    upper: false,
                },
                column::Steering::NONE,
            ],
        );
        let vertex = vertex::Vertex::new(vec![0.5, 0.5, 0.5]);
        let cands = selector.fractional(&vertex, &extreme_domain);
        assert_eq!(
            cands,
            vec![branch::Candidate::new(near_max_id, i64::MAX - 1)]
        );
        assert!(cands.iter().all(|c| c.below().checked_add(1).is_some()));

        let non_finite = vertex::Vertex::new(vec![f64::NAN, f64::INFINITY, f64::INFINITY]);
        assert_eq!(
            branch::Branching::below(
                &non_finite,
                near_max_id,
                domain::Interval::new(i64::MAX, i64::MAX),
            ),
            None
        );
        assert_eq!(
            branch::Branching::below(
                &non_finite,
                near_max_id,
                domain::Interval::new(i64::MAX - 1, i64::MAX),
            ),
            Some(branch::Candidate::new(near_max_id, i64::MAX - 1))
        );

        let min_only = domain::Domain::steered(
            vec![
                domain::Interval::new(i64::MIN, i64::MIN),
                domain::Interval::new(0, 0),
                domain::Interval::new(0, 0),
            ],
            vec![
                column::Steering {
                    lower: false,
                    upper: true,
                },
                column::Steering::NONE,
                column::Steering::NONE,
            ],
        );
        let min_vertex = vertex::Vertex::new(vec![0.5, 0.0, 0.0]);
        assert_eq!(selector.fallback(&min_vertex, &min_only), None);
    }
}
