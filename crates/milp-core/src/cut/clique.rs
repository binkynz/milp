//! Clique cut separation over the conflict graph.
//!
//! # References
//!
//! - Manfred W. Padberg (1973). On the facial structure of set packing polyhedra. Mathematical Programming 5(1):199-215.
//! - Alper Atamtürk, George L. Nemhauser, Martin W. P. Savelsbergh (2000). Conflict graphs in solving integer programming problems. European Journal of Operational Research 121(1):40-55.

use std::collections::{BTreeMap, BTreeSet};

use crate::control::{job, tally};
use crate::cut;
use crate::cut::{exact, separation};
use crate::lp::structure::conflict;
use crate::lp::{boxes, literal, map, vertex};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Clique<'a> {
    map: &'a map::Map,
    boxes: &'a boxes::Boxes,
    conflict: &'a conflict::ConflictGraph,
    point: &'a vertex::Vertex,
}

impl<'a> Clique<'a> {
    const CANDIDATES: usize = 300;
    const STARTS: usize = 64;

    pub(crate) fn new(
        map: &'a map::Map,
        boxes: &'a boxes::Boxes,
        conflict: &'a conflict::ConflictGraph,
        point: &'a vertex::Vertex,
    ) -> Clique<'a> {
        Clique {
            map,
            boxes,
            conflict,
            point,
        }
    }

    #[cfg(test)]
    pub(crate) fn separate(&self, pace: &mut job::Pace) -> separation::Separated {
        self.separate_budgeted(pace, u64::MAX)
    }

    pub(crate) fn separate_budgeted(
        &self,
        pace: &mut job::Pace,
        walk_budget: u64,
    ) -> separation::Separated {
        if walk_budget == 0 {
            return separation::Separated::new(Vec::new(), 0);
        }
        let mut candidates: Vec<(literal::Literal, f64)> = self
            .conflict
            .literals()
            .map(|literal| (literal, literal.value(self.point)))
            .filter(|(_, value)| *value > 1e-6)
            .collect();
        candidates.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
        candidates.truncate(Clique::CANDIDATES);

        let (edges, touched, tested, already_walked) =
            Adjacency::new(self.conflict, &candidates).read(pace, walk_budget);
        let tally = match already_walked {
            true => tally::Tally::separation(touched),
            false => tally::Tally::separation(touched)
                .add(tally::Tally::apart(tally::Apart::walk(tested))),
        };
        pace.meter(tally);
        let mut going = pace.did() == job::Verdict::Go;

        let mut remaining_walk = walk_budget.saturating_sub(tested);
        let (starts, walked): (Vec<Vec<literal::Literal>>, Vec<u64>) = edges
            .iter()
            .take(Clique::STARTS)
            .map_while(|(_, left, right)| {
                (going && remaining_walk > 0).then(|| {
                    let (clique, walked, verdict) =
                        self.grow(&candidates, (*left, *right), remaining_walk, pace);
                    remaining_walk = remaining_walk.saturating_sub(walked);
                    going = verdict == job::Verdict::Go;
                    (clique, walked)
                })
            })
            .unzip();
        let walked = walked.into_iter().fold(tested, u64::saturating_add);
        let over: Vec<&Vec<literal::Literal>> = starts
            .iter()
            .filter(|clique| {
                let sum: f64 = clique.iter().map(|literal| literal.value(self.point)).sum();
                sum > 1.0 + 1e-6
            })
            .collect();
        let mut grown: BTreeSet<&Vec<literal::Literal>> = BTreeSet::new();
        let distinct: Vec<&Vec<literal::Literal>> = over
            .iter()
            .copied()
            .filter(|clique| grown.insert(*clique))
            .collect();
        let cuts: Vec<cut::Cut> = distinct
            .iter()
            .filter_map(|clique| self.cut(clique))
            .collect();
        tracing::debug!(
            family = cut::Family::Clique.name(),
            touched,
            literals = self.conflict.literals().count(),
            candidates = candidates.len(),
            edges = edges.len(),
            starts = starts.len(),
            over = over.len(),
            distinct = distinct.len(),
            refused = distinct.len().saturating_sub(cuts.len()),
            derived = cuts.len(),
            "separated"
        );

        separation::Separated::apart(cuts, touched, tally::Apart::walk(walked))
    }

    fn grow(
        &self,
        candidates: &[(literal::Literal, f64)],
        (left, right): (literal::Literal, literal::Literal),
        walk_limit: u64,
        pace: &mut job::Pace,
    ) -> (Vec<literal::Literal>, u64, job::Verdict) {
        let mut walked = 0_u64;
        let mut ended = pace.did();
        let mut clique: Vec<(literal::Literal, Option<&[usize]>)> = vec![
            (left, self.conflict.membership(left)),
            (right, self.conflict.membership(right)),
        ];
        let mut sum = left.value(self.point) + right.value(self.point);
        let mut seen: BTreeSet<literal::Literal> = [left, right].into_iter().collect();

        // Phase 1: grow over high-value candidates first.
        for &(literal, value) in candidates {
            if ended != job::Verdict::Go || walked >= walk_limit {
                break;
            }
            if !seen.insert(literal) {
                continue;
            }
            let members = self.conflict.membership(literal);
            let before = walked;
            let fits = clique.iter().all(|(_, member_slice)| {
                let (shared, entries) = match (*member_slice, members) {
                    (Some(left_slice), Some(right_slice)) => {
                        conflict::ConflictGraph::slices_adjacent(left_slice, right_slice)
                    }
                    _ => (false, 0),
                };
                walked = walked.saturating_add(entries);
                shared
            });
            let step_entries = walked.saturating_sub(before).max(1);
            ended = pace.step(
                tally::Tally::apart(tally::Apart::walk(step_entries)),
                step_entries,
            );
            if fits {
                clique.push((literal, members));
                sum += value;
            }
        }

        // Skip zero-valued lifting if the clique is not yet violated and all positive literals
        // were already considered in `candidates`.
        let truncated = candidates.len() >= Clique::CANDIDATES;
        if (sum > 1.0 + 1e-6 || truncated) && ended == job::Verdict::Go && walked < walk_limit {
            let others: Vec<literal::Literal> = self
                .conflict
                .cliques(left)
                .flat_map(|c| c.iter().copied())
                .collect();
            let scan = others.len() as u64;
            walked = walked.saturating_add(scan);
            ended = pace.step(tally::Tally::apart(tally::Apart::walk(scan)), scan);
            for literal in others {
                if ended != job::Verdict::Go || walked >= walk_limit {
                    break;
                }
                let value = literal.value(self.point);
                if sum <= 1.0 + 1e-6 && value <= 1e-6 {
                    continue;
                }
                if !seen.insert(literal) {
                    continue;
                }
                let members = self.conflict.membership(literal);
                let before = walked;
                let fits = clique.iter().all(|(_, member_slice)| {
                    let (shared, entries) = match (*member_slice, members) {
                        (Some(left_slice), Some(right_slice)) => {
                            conflict::ConflictGraph::slices_adjacent(left_slice, right_slice)
                        }
                        _ => (false, 0),
                    };
                    walked = walked.saturating_add(entries);
                    shared
                });
                let step_entries = walked.saturating_sub(before).max(1);
                ended = pace.step(
                    tally::Tally::apart(tally::Apart::walk(step_entries)),
                    step_entries,
                );
                if fits {
                    clique.push((literal, members));
                    sum += value;
                }
            }
        }

        let mut grown: Vec<literal::Literal> =
            clique.into_iter().map(|(literal, _)| literal).collect();
        grown.sort();
        (grown, walked, ended)
    }

    fn cut(&self, clique: &[literal::Literal]) -> Option<cut::Cut> {
        let restored: Vec<((_, i128), i128)> =
            clique.iter().map(|literal| literal.restore(1)).collect();
        let upper = restored
            .iter()
            .fold(1, |upper, (_, constant)| upper - constant);

        exact::Derivation::new(restored.into_iter().map(|(term, _)| term), upper)?.cut(
            cut::Family::Clique,
            self.map,
            self.boxes,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Adjacency<'a> {
    conflict: &'a conflict::ConflictGraph,
    candidates: &'a [(literal::Literal, f64)],
}

impl<'a> Adjacency<'a> {
    pub(crate) fn new(
        conflict: &'a conflict::ConflictGraph,
        candidates: &'a [(literal::Literal, f64)],
    ) -> Adjacency<'a> {
        Adjacency {
            conflict,
            candidates,
        }
    }

    pub(crate) fn read(
        &self,
        pace: &mut job::Pace,
        walk_budget: u64,
    ) -> (
        Vec<(f64, literal::Literal, literal::Literal)>,
        u64,
        u64,
        bool,
    ) {
        let count = self.candidates.len() as u64;
        let membership_sum: u64 = self
            .candidates
            .iter()
            .filter_map(|(literal, _)| self.conflict.membership(*literal))
            .map(|slice| slice.len() as u64)
            .fold(0, u64::saturating_add);
        let pairwise = count.saturating_sub(1).saturating_mul(membership_sum);
        let walked: u64 = self
            .candidates
            .iter()
            .flat_map(|(literal, _)| self.conflict.cliques(*literal))
            .map(|clique| clique.len() as u64)
            .sum::<u64>()
            .saturating_add(count);
        let (pairs, touched, tested, already_walked) = match walked < pairwise {
            true => (self.walked(), walked, 0, false),
            false => {
                let (pairs, checked, tested) = self.pairwise_paced(Some(pace), walk_budget);
                (pairs, checked, tested, true)
            }
        };
        let mut edges: Vec<(f64, literal::Literal, literal::Literal)> = pairs
            .iter()
            .filter_map(|(left, right)| {
                let (left, left_value) = self.candidates.get(*left)?;
                let (right, right_value) = self.candidates.get(*right)?;
                Some((left_value + right_value, *left, *right))
            })
            .filter(|(sum, _, _)| *sum > 1e-6)
            .collect();
        edges.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then(left.1.cmp(&right.1))
                .then(left.2.cmp(&right.2))
        });

        (edges, touched, tested, already_walked)
    }

    #[cfg(test)]
    fn pairwise(&self) -> (BTreeSet<(usize, usize)>, u64) {
        let (pairs, _, tested) = self.pairwise_paced(None, u64::MAX);
        (pairs, tested)
    }

    fn pairwise_paced(
        &self,
        mut pace: Option<&mut job::Pace>,
        walk_budget: u64,
    ) -> (BTreeSet<(usize, usize)>, u64, u64) {
        if pace
            .as_deref_mut()
            .is_some_and(|pace| pace.did() != job::Verdict::Go)
        {
            return (BTreeSet::new(), 0, 0);
        }
        let members: Vec<Option<&[usize]>> = self
            .candidates
            .iter()
            .map(|(literal, _)| self.conflict.membership(*literal))
            .collect();
        let mut pairs = BTreeSet::new();
        let mut checked: u64 = 0;
        let mut tested: u64 = 0;

        for (at, left) in members.iter().enumerate() {
            let Some(left) = *left else {
                continue;
            };
            for (other, right) in members.iter().enumerate().skip(at + 1) {
                let Some(right) = *right else {
                    continue;
                };
                checked = checked.saturating_add(1);
                let (shared, walked) = conflict::ConflictGraph::slices_adjacent(left, right);
                let step = walked.max(1);
                tested = tested.saturating_add(walked);
                if shared {
                    pairs.insert((at, other));
                }
                if tested >= walk_budget
                    || pace.as_deref_mut().is_some_and(|pace| {
                        pace.step(tally::Tally::apart(tally::Apart::walk(step)), step)
                            != job::Verdict::Go
                    })
                {
                    return (pairs, checked, tested);
                }
            }
        }

        (pairs, checked, tested)
    }

    fn walked(&self) -> BTreeSet<(usize, usize)> {
        let positions: BTreeMap<literal::Literal, usize> = self
            .candidates
            .iter()
            .enumerate()
            .map(|(at, (literal, _))| (*literal, at))
            .collect();

        self.candidates
            .iter()
            .enumerate()
            .flat_map(|(at, (literal, _))| {
                self.conflict
                    .cliques(*literal)
                    .flat_map(|clique| clique.iter())
                    .filter_map(|other| positions.get(other).copied())
                    .filter(move |other| *other > at)
                    .map(move |other| (at, other))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_simplex::row;

    use crate::cut;
    use crate::cut::{base, clique, fixture};
    use crate::lp::structure::conflict;
    use crate::lp::{column as lp_column, literal, map, vertex};
    use crate::model::column;
    use crate::model::row as core_row;
    use crate::testing::{binaries, rng};

    fn columns(count: u32) -> (Vec<lp_column::Id>, map::Map) {
        let problem = binaries::Binaries::new(count).problem().unwrap();
        let (_, ids) = problem.engine().unwrap();
        let map = map::Map::new(&problem, &ids).unwrap();
        let ids = map.columns().map(|(id, _)| id).collect();

        (ids, map)
    }

    #[test]
    fn both_readings_of_the_adjacency_agree() {
        let (ids, _) = columns(8);
        let literals: Vec<literal::Literal> = ids
            .iter()
            .flat_map(|id| {
                [literal::Polarity::Positive, literal::Polarity::Negative]
                    .map(|polarity| literal::Literal::new(*id, polarity))
            })
            .collect();
        let mut edges = 0_usize;
        for seed in 0..2000 {
            let mut rng = rng::Rng::new(seed, 0xC11C);
            let cliques: Vec<Vec<literal::Literal>> = (0..rng.range(0, 6))
                .map(|_| {
                    let mut clique: Vec<literal::Literal> = rng
                        .shuffle(literals.clone())
                        .into_iter()
                        .take(rng.range(2, 5) as usize)
                        .collect();
                    clique.sort();
                    clique
                })
                .collect();
            let graph = conflict::ConflictGraph::new(cliques);
            let candidates: Vec<(literal::Literal, f64)> = rng
                .shuffle(literals.clone())
                .into_iter()
                .take(rng.range(0, 16) as usize)
                .map(|literal| (literal, rng.unit()))
                .collect();
            let adjacency = clique::Adjacency::new(&graph, &candidates);

            let walked = adjacency.walked();
            assert_eq!(walked, adjacency.pairwise().0, "seed {seed}");
            edges += walked.len();
        }

        assert!(edges > 5000, "{edges}");
    }

    #[test]
    fn a_pair_s_test_counts_the_clique_lists_it_walked() {
        let (ids, _) = columns(6);
        let literals: Vec<literal::Literal> = ids
            .iter()
            .map(|id| literal::Literal::new(*id, literal::Polarity::Positive))
            .collect();
        for seed in 0..500 {
            let mut rng = rng::Rng::new(seed, 0xADD5);
            let cliques: Vec<Vec<literal::Literal>> = (0..rng.range(0, 8))
                .map(|_| {
                    let mut clique: Vec<literal::Literal> = rng
                        .shuffle(literals.clone())
                        .into_iter()
                        .take(rng.range(2, 4) as usize)
                        .collect();
                    clique.sort();
                    clique
                })
                .collect();
            let graph = conflict::ConflictGraph::new(cliques);
            for left in &literals {
                for right in &literals {
                    let (shared, walked) = graph.adjacency(*left, *right);
                    let (held_left, held_right) = (
                        graph.cliques(*left).count() as u64,
                        graph.cliques(*right).count() as u64,
                    );
                    assert_eq!(shared, graph.adjacent(*left, *right), "seed {seed}");
                    assert!(walked <= held_left + held_right, "seed {seed}");
                    assert_eq!(
                        walked == 0,
                        held_left == 0 || held_right == 0,
                        "seed {seed}"
                    );
                }
            }
        }
    }

    fn program(rng: &mut rng::Rng) -> fixture::Mixed {
        let count = rng.range(3, 5) as usize;
        let mut columns = vec![(0, 1, column::Integrality::Integer); count];
        columns.push((0, 2, column::Integrality::Continuous));
        let mut rows = Vec::new();
        for _ in 0..rng.range(1, 4) {
            let terms: Vec<i64> = (0..=count).map(|_| rng.range(0, 8) as i64 - 3).collect();
            let range = match rng.range(0, 2) {
                0 => row::Range::AtMost(rng.range(0, 6) as i64 - 1),
                1 => row::Range::AtLeast(rng.range(0, 4) as i64 - 3),
                _ => row::Range::Equal(rng.range(0, 4) as i64 - 1),
            };
            let probe = fixture::Mixed::new(columns.clone(), Vec::new());
            if terms.iter().any(|value| *value != 0) && probe.reaches(&terms, range) {
                rows.push((terms, range));
            }
        }

        fixture::Mixed::new(columns, rows)
    }

    #[test]
    fn every_clique_cut_holds_at_every_point() {
        let mut cuts = 0_usize;
        for seed in 0..3000 {
            let mut rng = rng::Rng::new(seed, 0xC1F0);
            let mixed = program(&mut rng);
            if mixed.rows().is_empty() {
                continue;
            }
            let proposed = fixture::Proposed::new(BTreeMap::from([(
                base::BasePurpose::ConflictRows,
                (0..mixed.rows().len() as u32)
                    .flat_map(|row| {
                        [1, -1].map(|side| base::BaseRecipe::row(core_row::Id::new(row), side))
                    })
                    .collect(),
            )]));
            let point = vertex::Vertex::new(
                mixed
                    .columns()
                    .iter()
                    .map(|(lower, upper, _)| rng.uniform(*lower as f64, *upper as f64))
                    .collect(),
            );
            let enumeration = fixture::Enumeration::new(&mixed);
            for cut in proposed
                .cuts(&mixed, &point)
                .iter()
                .filter(|cut| cut.family() == cut::Family::Clique)
            {
                cuts += 1;
                if let Err(fault) = enumeration.cut(cut) {
                    panic!("seed {seed}: {fault} in {mixed:?}");
                }
            }
        }

        assert!(cuts > 300, "{cuts}");
    }

    #[test]
    fn clique_grow_stops_promptly_under_a_tight_budget() -> Result<(), String> {
        use std::sync::Arc;

        use crate::control::{self, job, work};
        use crate::lp::{self, boxes, formulation};

        let count = 2_000_u32;
        let problem = binaries::Binaries::new(count)
            .problem()
            .ok_or_else(|| String::from("binary problem build failed"))?;
        let form =
            formulation::Formulation::new(Arc::new(problem)).map_err(|err| format!("{err:?}"))?;
        let map = form.map().clone();
        let node_lp = lp::NodeLp::new(form);
        let boxes =
            boxes::Boxes::read(&node_lp, &[]).ok_or_else(|| String::from("boxes read failed"))?;
        let literals: Vec<literal::Literal> = map
            .columns()
            .map(|(id, _)| literal::Literal::new(id, literal::Polarity::Positive))
            .collect();
        let graph = conflict::ConflictGraph::new(vec![literals]);
        let point: Vec<f64> = [0.6, 0.6]
            .into_iter()
            .chain(std::iter::repeat_n(0.0, count as usize - 2))
            .collect();
        let point = vertex::Vertex::new(point);
        let limit = work::Units::new(256);
        let grain = work::Grain::new(work::Units::new(64), work::Units::new(64));
        let job = job::Job::new(work::Limit::At(limit), None);
        let mut pace = job::Pace::new(Some(&job), control::Point::RootRound, grain);

        let separated = clique::Clique::new(&map, &boxes, &graph, &point).separate(&mut pace);
        assert_ne!(pace.did(), job::Verdict::Go);
        assert!(separated.counted_apart().walked() < 20_000, "{separated:?}");
        Ok(())
    }
}
