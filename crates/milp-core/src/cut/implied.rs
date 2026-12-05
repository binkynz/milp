//! Implied-bound cuts.
//!
//! # References
//!
//! - K. L. Hoffman, M. Padberg (1991). Improving LP-representations of zero-one linear programs for branch-and-cut. ORSA Journal on Computing 3(2):121-134.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität Berlin. Published by Cuvillier, Göttingen, 2009.

use milp_simplex::bound;

use crate::cut::settings::implied;
use crate::cut::{self, exact, separation};
use crate::lp::structure::implied_bound;
use crate::lp::{boxes, change, literal, map, vertex};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Implied<'a> {
    map: &'a map::Map,
    root: &'a boxes::Boxes,
    node: &'a boxes::Boxes,
    bounds: &'a implied_bound::ImpliedBounds,
    point: &'a vertex::Vertex,
    settings: implied::Implied,
}

impl<'a> Implied<'a> {
    const STRICT: f64 = 1e-9;

    pub(crate) fn new(
        map: &'a map::Map,
        (root, node): (&'a boxes::Boxes, &'a boxes::Boxes),
        bounds: &'a implied_bound::ImpliedBounds,
        point: &'a vertex::Vertex,
        settings: implied::Implied,
    ) -> Implied<'a> {
        Implied {
            map,
            root,
            node,
            bounds,
            point,
            settings,
        }
    }

    pub(crate) fn separate_budgeted(&self, entry_budget: u64) -> separation::Separated {
        let mut touched = self.bounds.tightenings().len() as u64;
        let mut candidates = 0_usize;
        let mut found: Vec<cut::Cut> = self
            .bounds
            .tightenings()
            .iter()
            .filter_map(|change| self.unit(*change))
            .collect();
        for (column, side, records) in self.bounds.sides() {
            if touched >= entry_budget {
                break;
            }
            touched = touched.saturating_add(records.len() as u64);
            let (Some(held), Some(here)) =
                (self.root.column_sides(column), self.node.column(column))
            else {
                continue;
            };
            let end = match side {
                bound::Side::Upper => held.1,
                bound::Side::Lower => held.0,
            };
            let Some(end) = end.finite().filter(|_| !here.fixed()) else {
                continue;
            };
            let x = self.point.value(column);
            let mut tried: Vec<(f64, usize, &implied_bound::ImpliedBound)> = records
                .iter()
                .enumerate()
                .filter_map(|(at, record)| {
                    let y = record.literal().column();
                    if self.node.column(y).is_none_or(|range| range.fixed()) {
                        return None;
                    }
                    let value = self.point.value(y);
                    let false_by = match record.literal().polarity() {
                        literal::Polarity::Positive => 1.0 - value,
                        literal::Polarity::Negative => value,
                    };
                    let beta = record.bound().approximate();
                    let score = beta + (end as f64 - beta) * false_by;
                    let broken = match side {
                        bound::Side::Upper => x > score + Implied::STRICT,
                        bound::Side::Lower => x < score - Implied::STRICT,
                    };
                    broken.then_some((score, at, record))
                })
                .collect();
            tried.sort_by(|(left, a, _), (right, b, _)| {
                let order = match side {
                    bound::Side::Upper => left.total_cmp(right),
                    bound::Side::Lower => right.total_cmp(left),
                };
                order.then(a.cmp(b))
            });
            candidates = candidates.saturating_add(tried.len());
            if self.settings.per_side == implied::PerSide::Tightest {
                tried.truncate(1);
            }
            found.extend(
                tried
                    .into_iter()
                    .filter_map(|(_, _, record)| self.cut(record, end)),
            );
        }
        let derived = found.len();
        let least = self.settings.min_efficacy.approximate();
        let mut kept: Vec<(f64, usize, cut::Cut)> = found
            .into_iter()
            .enumerate()
            .filter_map(|(at, cut)| {
                let efficacy = cut.efficacy(self.point);
                (efficacy.is_finite() && efficacy >= least).then_some((efficacy, at, cut))
            })
            .collect();
        kept.sort_by(|(left, a, _), (right, b, _)| right.total_cmp(left).then(a.cmp(b)));
        kept.truncate(usize::try_from(self.settings.per_round.get()).unwrap_or(usize::MAX));
        kept.sort_by_key(|(_, at, _)| *at);
        tracing::debug!(
            family = cut::Family::Implied.name(),
            touched,
            records = self.bounds.len(),
            tightenings = self.bounds.tightenings().len(),
            candidates,
            derived,
            kept = kept.len(),
            "separated"
        );

        separation::Separated::new(kept.into_iter().map(|(_, _, cut)| cut).collect(), touched)
    }

    fn cut(&self, record: &implied_bound::ImpliedBound, end: i64) -> Option<cut::Cut> {
        let (p, q) = (record.bound().numerator(), record.bound().denominator());
        let qe = q.checked_mul(i128::from(end))?;
        let x = record.column();
        let y = record.literal().column();
        let positive = record.literal().polarity() == literal::Polarity::Positive;
        let (terms, upper) = match (record.side(), positive) {
            (bound::Side::Upper, true) => ([(x, q), (y, qe.checked_sub(p)?)], qe),
            (bound::Side::Upper, false) => ([(x, q), (y, p.checked_sub(qe)?)], p),
            (bound::Side::Lower, true) => ([(x, -q), (y, p.checked_sub(qe)?)], -qe),
            (bound::Side::Lower, false) => ([(x, -q), (y, qe.checked_sub(p)?)], -p),
        };
        let boxes = self.root.joined(record.validity())?;

        exact::Derivation::new(terms, upper)?.cut(cut::Family::Implied, self.map, &boxes)
    }

    fn unit(&self, change: change::Change) -> Option<cut::Cut> {
        let value = i128::from(change.value());
        let (coefficient, upper) = match change.side() {
            bound::Side::Upper => (1, value),
            bound::Side::Lower => (-1, value.checked_neg()?),
        };
        let cut = exact::Derivation::new([(change.column(), coefficient)], upper)?.cut(
            cut::Family::Implied,
            self.map,
            self.root,
        )?;

        (cut.activity(self.point) > cut.upper() as f64 + Implied::STRICT).then_some(cut)
    }
}

#[cfg(test)]
mod tests {
    use milp_simplex::row;

    use crate::control::{self, work};
    use crate::cut;
    use crate::cut::separation::state;
    use crate::cut::settings::implied;
    use crate::cut::{base, context, families, fixture, gomory, separation, settings};
    use crate::lp::vertex;
    use crate::model::{column, level};
    use crate::testing::{mixed as drawn, rng};

    const INTEGER: column::Integrality = column::Integrality::Integer;
    const CONTINUOUS: column::Integrality = column::Integrality::Continuous;

    fn cuts(
        mixed: &fixture::Mixed,
        point: &[f64],
        probe: implied::Probe,
        all: bool,
    ) -> Vec<cut::Cut> {
        let mut lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);
        let families = families::Families::of(families::Mode::Off).with(cut::Family::Implied);
        let settings = settings::Settings {
            implied: implied::Implied {
                probe,
                per_side: match all {
                    true => implied::PerSide::All,
                    false => implied::PerSide::Tightest,
                },
                ..implied::Implied::default()
            },
            ..settings::Settings::default()
        };
        let separation = separation::Separation::new(
            lp.formulation(),
            level::Id::new(0),
            &boxes,
            &base::ClassBases::new(),
            (
                context::Context::running(families, settings),
                &mut state::Progress::idle(),
            ),
        )
        .expect("an idle progress never stops");
        let point = vertex::Vertex::new(point.to_vec());
        let (found, rest) = separation.run(
            separation::Run {
                families,
                settings: gomory::settings::Settings::default(),
                boxes: &boxes,
                tableau: &boxes,
                point: &point,
                from: cut::Family::FIRST,
                grain: work::Grain::new(work::Units::new(u64::MAX), work::Units::new(u64::MAX)),
                job: None,
                at: control::Point::RootRound,
                weights: work::Weights::default(),
                cglp: separation::CglpGate::Off,
                allocation: crate::cut::scheduler::RoundAllocation::unlimited(),
                gomory_isolation: separation::GomoryIsolation::Apart,
                cglp_allowance: work::Units::new(u64::MAX),
            },
            &mut lp,
            &mut None,
        );
        assert_eq!(rest, None);

        found
            .into_iter()
            .flat_map(|found| found.into_cuts())
            .collect()
    }

    #[test]
    fn a_big_m_row_gives_its_hull_where_the_point_breaks_it() {
        let mixed = fixture::Mixed::new(
            vec![(0, 7, INTEGER), (0, 1, INTEGER)],
            vec![(vec![1, 10], row::Range::AtMost(10))],
        );
        let found = cuts(&mixed, &[5.0, 0.5], implied::Probe::Off, false);
        let cut = found.first().unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(cut.family(), cut::Family::Implied);
        assert_eq!(
            (
                cut.terms().iter().map(|(_, a)| *a).collect::<Vec<_>>(),
                cut.upper()
            ),
            (vec![1, 7], 7)
        );
        assert!((cut.activity(&vertex::Vertex::new(vec![5.0, 0.5])) - 8.5).abs() < 1e-9);
        fixture::Enumeration::new(&mixed).cut(cut).unwrap();

        assert!(cuts(&mixed, &[5.0, 0.25], implied::Probe::Off, false).is_empty());
    }

    #[test]
    fn a_fractional_bound_is_scaled_and_an_integer_one_rounded() {
        for (kind, terms, upper) in [(CONTINUOUS, vec![3, 5], 12), (INTEGER, vec![1, 2], 4)] {
            let mixed = fixture::Mixed::new(
                vec![(0, 4, kind), (0, 1, INTEGER), (0, 5, CONTINUOUS)],
                vec![(vec![3, 7, 1], row::Range::AtMost(14))],
            );
            let found = cuts(&mixed, &[4.0, 0.5, 0.0], implied::Probe::Off, false);
            let cut = found
                .iter()
                .find(|cut| cut.terms().iter().all(|(id, _)| id.slot() < 2))
                .unwrap();
            assert_eq!(
                (
                    cut.terms().iter().map(|(_, a)| *a).collect::<Vec<_>>(),
                    cut.upper()
                ),
                (terms, upper)
            );
            fixture::Enumeration::new(&mixed).cut(cut).unwrap();
        }
    }

    fn program(seed: u64, rng: &mut rng::Rng) -> fixture::Mixed {
        let drawn = drawn::Mixed::draw(seed);
        let columns: Vec<(i64, i64, column::Integrality)> = drawn
            .integers
            .iter()
            .map(|(lower, upper)| (*lower, *upper, INTEGER))
            .chain(
                drawn
                    .continuous
                    .iter()
                    .map(|(lower, upper)| (*lower, *upper, CONTINUOUS)),
            )
            .collect();
        let mut rows = drawn.rows.clone();
        let binaries: Vec<usize> = columns
            .iter()
            .enumerate()
            .filter(|(_, (lower, upper, kind))| (*lower, *upper, *kind) == (0, 1, INTEGER))
            .map(|(slot, _)| slot)
            .collect();
        if let (Some(y), true) = (binaries.get(rng.range(0, 3) as usize), rng.range(0, 1) == 0) {
            let x = rng.range(0, columns.len() as u64 - 1) as usize;
            if x != *y {
                let big = 2 + rng.range(0, 6) as i64;
                let mut terms = vec![0; columns.len()];
                *terms.get_mut(x).unwrap() = 1;
                *terms.get_mut(*y).unwrap() = big;
                rows.push((terms, row::Range::AtMost(big)));
            }
        }

        fixture::Mixed::new(columns, rows)
    }

    #[test]
    fn every_implied_cut_holds_at_every_point() {
        let (mut found, mut probed) = (0_usize, 0_usize);
        for seed in 0..3000 {
            let mut rng = rng::Rng::new(seed, 0x1B9D);
            let mixed = program(seed, &mut rng);
            if mixed
                .columns()
                .iter()
                .filter(|(_, _, kind)| *kind == CONTINUOUS)
                .count()
                > 2
                || mixed.rows().is_empty()
            {
                continue;
            }
            let enumeration = fixture::Enumeration::new(&mixed);
            let point: Vec<f64> = mixed
                .columns()
                .iter()
                .map(|(lower, upper, _)| match rng.range(0, 2) {
                    0 => *lower as f64 + (upper - lower) as f64 * rng.range(0, 4) as f64 / 4.0,
                    _ => rng.uniform(*lower as f64, *upper as f64),
                })
                .collect();
            for (probe, all) in [
                (implied::Probe::Off, false),
                (implied::Probe::On, false),
                (implied::Probe::On, true),
            ] {
                for cut in cuts(&mixed, &point, probe, all) {
                    assert_eq!(cut.family(), cut::Family::Implied);
                    found += 1;
                    probed += usize::from(probe == implied::Probe::On);
                    if let Err(fault) = enumeration.cut(&cut) {
                        panic!("seed {seed}, {probe:?}: {fault} in {mixed:?}");
                    }
                }
            }
        }

        assert!(found > 1500 && probed > 1000, "{found} {probed}");
    }
}
