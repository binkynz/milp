//! Skip {0,1/2} separation when a laminar-family test shows the system totally unimodular, because no such cut can then be violated.

use std::collections::{BTreeMap, BTreeSet};

use crate::control::job;
use crate::cut;
use crate::cut::exact;
use crate::cut::separation::{self, state};
use crate::lp::{column, map};
use crate::model::column as core_column;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Unimodular<'a> {
    map: &'a map::Map,
}

impl<'a> Unimodular<'a> {
    const CHECKS: u64 = 20 * 500 * 500;

    pub(crate) fn new(map: &'a map::Map) -> Unimodular<'a> {
        Unimodular { map }
    }

    pub(crate) fn violation(
        &self,
        candidates: &[exact::Derivation],
        progress: &mut state::Progress,
    ) -> Option<(separation::Violation, u64)> {
        let integer: Vec<&exact::Derivation> = candidates
            .iter()
            .filter(|base| {
                base.terms().all(|(id, _)| {
                    self.map.integrality(id) == Some(core_column::Integrality::Integer)
                })
            })
            .collect();
        let unit = integer
            .iter()
            .filter(|base| base.terms().all(|(_, value)| value.abs() == 1))
            .count();
        let rows: Vec<Vec<(column::Id, i128)>> = integer
            .iter()
            .map(|base| Unimodular::signed(base))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let owners: BTreeMap<column::Id, Vec<usize>> =
            rows.iter()
                .enumerate()
                .fold(BTreeMap::new(), |mut owners, (at, row)| {
                    for (id, _) in row {
                        owners.entry(*id).or_default().push(at);
                    }
                    owners
                });
        let shared = owners.values().filter(|owned| owned.len() > 1).count();
        let (crossed, checks) = match unit == integer.len() {
            true => Unimodular::crossed(&rows, &owners, progress)?,
            false => (None, 0),
        };
        let violation = match crossed {
            Some(0) => separation::Violation::Impossible,
            _ => separation::Violation::Possible,
        };
        tracing::debug!(
            family = cut::Family::ZeroHalf.name(),
            proposed = candidates.len(),
            integer = integer.len(),
            unit,
            rows = rows.len(),
            columns = owners.len(),
            shared,
            crossed = crossed.unwrap_or(0),
            checks,
            skipped = u64::from(violation == separation::Violation::Impossible),
            "structure"
        );

        Some((violation, checks))
    }

    fn crossed(
        rows: &[Vec<(column::Id, i128)>],
        owners: &BTreeMap<column::Id, Vec<usize>>,
        progress: &mut state::Progress,
    ) -> Option<(Option<u64>, u64)> {
        let mut checks: u64 = 0;
        let mut crossed: u64 = 0;
        for owned in owners.values().filter(|owned| owned.len() > 1) {
            let before = checks;
            let mut chain: Vec<&Vec<(column::Id, i128)>> =
                owned.iter().filter_map(|at| rows.get(*at)).collect();
            chain.sort_by_key(|row| row.len());
            let broken = chain
                .iter()
                .any(|row| row.iter().any(|(_, value)| *value != 1))
                || chain.windows(2).any(|pair| match pair {
                    [smaller, larger] => {
                        checks = checks.saturating_add(smaller.len() as u64);
                        !smaller
                            .iter()
                            .all(|term| larger.binary_search(term).is_ok())
                    }
                    _ => false,
                });
            if progress.step(checks.saturating_sub(before)) != job::Verdict::Go {
                return None;
            }
            if checks > Unimodular::CHECKS {
                return Some((None, checks));
            }
            crossed = crossed.saturating_add(u64::from(broken));
        }

        Some((Some(crossed), checks))
    }

    fn signed(base: &exact::Derivation) -> Vec<(column::Id, i128)> {
        let sign = base.terms().next().map_or(1, |(_, value)| value.signum());

        base.terms()
            .map(|(id, value)| (id, value.saturating_mul(sign)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_simplex::row;

    use crate::control::{self, job, work};
    use crate::cut::separation::{self, state};
    use crate::cut::{base, exact, fixture, unimodular, zerohalf};
    use crate::lp::vertex;
    use crate::model::column;
    use crate::model::row as core_row;
    use crate::testing::rng;

    const INTEGER: column::Integrality = column::Integrality::Integer;

    fn candidates(mixed: &fixture::Mixed) -> Vec<exact::Derivation> {
        let lp = mixed.lp();
        let boxes = fixture::Mixed::boxes(&lp);

        (0..mixed.rows().len() as u32)
            .flat_map(|row| [1, -1].map(|side| base::BaseRecipe::row(core_row::Id::new(row), side)))
            .filter_map(|recipe| {
                exact::Derivation::of_recipe(&recipe, lp.formulation().problem(), &boxes)
            })
            .collect()
    }

    fn verdict(mixed: &fixture::Mixed) -> separation::Violation {
        let lp = mixed.lp();

        unimodular::Unimodular::new(lp.formulation().map())
            .violation(&candidates(mixed), &mut state::Progress::idle())
            .expect("an idle progress never stops")
            .0
    }

    fn rows(rows: &[(&[i64], row::Range)]) -> Vec<(Vec<i64>, row::Range)> {
        rows.iter()
            .map(|(terms, range)| (terms.to_vec(), *range))
            .collect()
    }

    #[test]
    fn only_laminar_rows_of_ones_pass() {
        let columns = vec![(0, 1, INTEGER); 4];
        let passes = |terms: &[(&[i64], row::Range)]| {
            verdict(&fixture::Mixed::new(columns.clone(), rows(terms)))
        };
        let one = row::Range::AtMost(1);

        assert_eq!(
            passes(&[(&[1, 1, 1, 0], row::Range::Equal(1)), (&[1, 1, 0, 0], one)]),
            separation::Violation::Impossible
        );
        assert_eq!(
            passes(&[(&[1, 1, 0, 0], one), (&[0, 0, 1, -1], one)]),
            separation::Violation::Impossible
        );
        assert_eq!(
            passes(&[(&[1, 1, 0, 0], one), (&[0, 1, 1, 0], one)]),
            separation::Violation::Possible
        );
        assert_eq!(
            passes(&[
                (&[1, 1, 1, 0], one),
                (&[1, -1, 0, 0], row::Range::AtMost(0))
            ]),
            separation::Violation::Possible
        );
        assert_eq!(
            passes(&[(&[2, 1, 0, 0], row::Range::AtMost(2))]),
            separation::Violation::Possible
        );
    }

    fn program(rng: &mut rng::Rng) -> fixture::Mixed {
        let count = rng.range(3, 4) as usize;
        let columns: Vec<(i64, i64, column::Integrality)> = (0..count)
            .map(|_| {
                let (lower, upper) = *[(0, 1), (0, 2), (-1, 1)]
                    .get(rng.range(0, 2) as usize)
                    .unwrap();
                (lower, upper, INTEGER)
            })
            .collect();
        let laminar = rng.range(0, 1) == 0;
        let sign = *[1, -1].get(rng.range(0, 1) as usize).unwrap();
        let mut drawn = Vec::new();
        for at in 0..rng.range(2, 3) as usize {
            let terms: Vec<i64> = (0..count)
                .map(|slot| match laminar {
                    true => i64::from(slot <= at + 1) * sign,
                    false => *[0, 1, -1, 2].get(rng.range(0, 3) as usize).unwrap(),
                })
                .collect();
            let right = rng.range(0, 3) as i64 - 1;
            let range = match rng.range(0, 2) {
                0 => row::Range::AtMost(right),
                1 => row::Range::AtLeast(right),
                _ => row::Range::Equal(right),
            };
            let probe = fixture::Mixed::new(columns.clone(), Vec::new());
            if terms.iter().any(|value| *value != 0) && probe.reaches(&terms, range) {
                drawn.push((terms, range));
            }
        }

        fixture::Mixed::new(columns, drawn)
    }

    fn points(mixed: &fixture::Mixed) -> Vec<Vec<f64>> {
        let doubled = mixed.columns().iter().fold(
            vec![Vec::new()],
            |points: Vec<Vec<i64>>, (lower, upper, _)| {
                points
                    .iter()
                    .flat_map(|point| {
                        (2 * lower..=2 * upper)
                            .map(move |value| [point.clone(), vec![value]].concat())
                    })
                    .collect()
            },
        );

        doubled
            .into_iter()
            .filter(|point| {
                mixed.rows().iter().all(|(terms, range)| {
                    let twice: i64 = terms.iter().zip(point).map(|(a, x)| a * x).sum();
                    match range {
                        row::Range::AtMost(upper) => twice <= 2 * upper,
                        row::Range::AtLeast(lower) => twice >= 2 * lower,
                        row::Range::Equal(value) => twice == 2 * value,
                        row::Range::Between(between) => {
                            2 * between.lower() <= twice && twice <= 2 * between.upper()
                        }
                    }
                })
            })
            .map(|point| point.into_iter().map(|value| value as f64 / 2.0).collect())
            .collect()
    }

    #[test]
    fn a_skipped_system_has_no_violated_zero_half_cut() {
        let mut tally: BTreeMap<(separation::Violation, bool), usize> = BTreeMap::new();
        for seed in 0..600 {
            let mut rng = rng::Rng::new(seed, 0x2E40);
            let mixed = program(&mut rng);
            if mixed.rows().is_empty() {
                continue;
            }
            let lp = mixed.lp();
            let boxes = fixture::Mixed::boxes(&lp);
            let map = lp.formulation().map();
            let bases = candidates(&mixed);
            let verdict = unimodular::Unimodular::new(map)
                .violation(&bases, &mut state::Progress::idle())
                .expect("an idle progress never stops")
                .0;
            let enumeration = fixture::Enumeration::new(&mixed);
            for point in points(&mixed) {
                let vertex = vertex::Vertex::new(point.clone());
                let cuts = zerohalf::ZeroHalf::new(map, &boxes, &vertex)
                    .separate(
                        &bases,
                        &mut job::Pace::new(
                            None,
                            control::Point::RootRound,
                            work::Grain::new(
                                work::Units::new(u64::MAX),
                                work::Units::new(u64::MAX),
                            ),
                        ),
                    )
                    .into_cuts();
                for cut in &cuts {
                    if let Err(fault) = enumeration.cut(cut) {
                        panic!("seed {seed}: {fault} in {mixed:?}");
                    }
                }
                let violated = cuts
                    .iter()
                    .any(|cut| cut.activity(&vertex) > cut.upper() as f64 + 1e-9);
                assert!(
                    !(verdict == separation::Violation::Impossible && violated),
                    "seed {seed}: {cuts:?} violated at {point:?} in {mixed:?}"
                );
                *tally.entry((verdict, violated)).or_default() += 1;
            }
        }

        let count = |verdict, violated| tally.get(&(verdict, violated)).copied().unwrap_or(0);
        assert!(
            count(separation::Violation::Impossible, false) > 2000
                && count(separation::Violation::Possible, true) > 100,
            "{tally:?}"
        );
    }
}
