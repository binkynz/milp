use std::sync::Arc;

use milp_core::model::column as core_column;
use milp_core::model::row as core_row;
use milp_core::model::{builder, level, priority, problem};
use milp_core::space::{lazy, point};
use milp_core::testing::{charge, rng, veto};
use milp_simplex::{column, row};

// What each group of binaries carries: a charge drawn in a shape, which owns a column of its own
// costed one in the objective, or a veto of a drawn set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Charge(charge::Shape),
    Veto(veto::Reach),
}

// A tiny binary program drawn from a seed: one to three groups of one to three binaries, each
// with its family, up to two rows over the binaries that a drawn point meets, and an objective
// over the binaries; a charge's owned column follows its group's binaries' columns, boxed to the
// charge's largest value.
#[derive(Clone, Debug)]
pub struct Instance {
    binaries: usize,
    rows: Vec<(Vec<i64>, row::Range)>,
    objective: Vec<i64>,
    charges: Vec<charge::Charge>,
    vetoes: Vec<veto::Veto>,
}

impl Instance {
    pub fn draw(seed: u64, kind: Kind) -> Instance {
        let mut rng = rng::Rng::new(seed, 0x1A2B);
        let groups: Vec<Vec<usize>> = (0..rng.range(1, 3))
            .scan(0_usize, |next, _| {
                let size = rng.range(1, 3) as usize;
                let group = (*next..*next + size).collect();
                *next += size;
                Some(group)
            })
            .collect();
        let binaries: usize = groups.iter().map(Vec::len).sum();
        let met: Vec<i64> = (0..binaries).map(|_| rng.range(0, 1) as i64).collect();
        let rows = (0..rng.range(0, 2))
            .map(|_| {
                let terms: Vec<i64> = (0..binaries).map(|_| rng.range(0, 4) as i64 - 2).collect();
                let activity: i64 = terms.iter().zip(&met).map(|(a, x)| a * x).sum();
                let range = match rng.range(0, 1) {
                    0 => row::Range::AtMost(activity + rng.range(0, 1) as i64),
                    _ => row::Range::AtLeast(activity - rng.range(0, 1) as i64),
                };
                (terms, range)
            })
            .collect();
        let objective = (0..binaries).map(|_| rng.range(0, 9) as i64 - 6).collect();
        let column = |slot: usize| core_column::Id::new(slot as u32);
        let mut charges = Vec::new();
        let mut vetoes = Vec::new();
        for (at, group) in groups.iter().enumerate() {
            let family = lazy::Id::new(at as u32);
            let columns: Vec<core_column::Id> = group.iter().map(|slot| column(*slot)).collect();
            match kind {
                Kind::Charge(shape) => charges.push(
                    charge::Charge::draw(family, columns, column(binaries + at), (seed, 9, shape))
                        .unwrap(),
                ),
                Kind::Veto(reach) => {
                    vetoes.push(veto::Veto::draw(family, columns, (seed, reach)).unwrap())
                }
            }
        }

        Instance {
            binaries,
            rows,
            objective,
            charges,
            vetoes,
        }
    }

    pub fn problem(&self) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        let binary = column::Bounds::new(0, 1).unwrap();
        for _ in 0..self.binaries {
            built
                .column(binary, core_column::Integrality::Integer)
                .unwrap();
        }
        for listed in &self.charges {
            built
                .column(
                    column::Bounds::new(0, listed.most()).unwrap(),
                    core_column::Integrality::Integer,
                )
                .unwrap();
        }
        for (slot, (terms, range)) in self.rows.iter().enumerate() {
            built
                .row(
                    Instance::terms(terms),
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
        let costs: Vec<i64> = self
            .objective
            .iter()
            .copied()
            .chain(self.charges.iter().map(|_| 1))
            .collect();
        let objective = built.objective(Instance::terms(&costs)).unwrap();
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
        built
            .priorities(vec![Some(priority::Class::new(0)); costs.len()], None)
            .unwrap();
        let listed: Vec<Arc<dyn lazy::LazyFamily + Send + Sync>> = self
            .charges
            .iter()
            .map(|listed| {
                let family: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(listed.clone());
                family
            })
            .chain(self.vetoes.iter().map(|listed| {
                let family: Arc<dyn lazy::LazyFamily + Send + Sync> = Arc::new(listed.clone());
                family
            }))
            .collect();

        built
            .build()
            .with_families(lazy::Families::new(listed))
            .unwrap()
    }

    // The number of columns: the binaries, then a charge's owned column per group.
    pub fn width(&self) -> usize {
        self.binaries + self.charges.len()
    }

    // Every assignment of the binaries, in lexicographic order, each owned column at zero.
    pub fn assignments(&self) -> Vec<point::Point> {
        (0..1_u32 << self.binaries)
            .map(|set| {
                point::Point::new(
                    (0..self.width())
                        .map(|slot| match slot < self.binaries {
                            true => i64::from((set >> (self.binaries - 1 - slot)) & 1),
                            false => 0,
                        })
                        .collect(),
                )
            })
            .collect()
    }

    // Whether the binaries meet every row and the point's owned columns their boxes.
    pub fn meets(&self, point: &point::Point) -> bool {
        let values = point.values();
        let boxed = values.len() == self.width()
            && values
                .iter()
                .take(self.binaries)
                .all(|value| (0..=1).contains(value))
            && self
                .charges
                .iter()
                .zip(values.iter().skip(self.binaries))
                .all(|(listed, value)| (0..=listed.most()).contains(value));

        boxed
            && self.rows.iter().all(|(terms, range)| {
                let activity: i128 = terms
                    .iter()
                    .zip(values)
                    .map(|(a, x)| i128::from(*a) * i128::from(*x))
                    .sum();
                match range {
                    row::Range::AtMost(upper) => activity <= i128::from(*upper),
                    row::Range::AtLeast(lower) => activity >= i128::from(*lower),
                    row::Range::Equal(value) => activity == i128::from(*value),
                    row::Range::Between(between) => {
                        i128::from(between.lower()) <= activity
                            && activity <= i128::from(between.upper())
                    }
                }
            })
    }

    // The objective as the program states it: the binaries' costs and each owned column's value.
    pub fn value(&self, point: &point::Point) -> i128 {
        self.objective
            .iter()
            .chain(self.charges.iter().map(|_| &1))
            .zip(point.values())
            .map(|(c, x)| i128::from(*c) * i128::from(*x))
            .sum()
    }

    // The value a point's binaries truly take: their costs and each group's charge, or none
    // where a veto refuses them.
    pub fn true_value(&self, point: &point::Point) -> Option<i128> {
        if self.vetoes.iter().any(|listed| listed.forbids(point)) {
            return None;
        }
        let charged: i128 = self
            .charges
            .iter()
            .map(|listed| listed.charge(point).map(i128::from))
            .sum::<Option<i128>>()?;
        let costs: i128 = self
            .objective
            .iter()
            .zip(point.values())
            .map(|(c, x)| i128::from(*c) * i128::from(*x))
            .sum();

        Some(costs + charged)
    }

    // The binaries of a point, which a refusal reads.
    pub fn pattern(&self, point: &point::Point) -> Vec<i64> {
        point.values().iter().take(self.binaries).copied().collect()
    }

    fn terms(values: &[i64]) -> Vec<(core_column::Id, i64)> {
        values
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != 0)
            .map(|(slot, value)| (core_column::Id::new(slot as u32), *value))
            .collect()
    }
}
