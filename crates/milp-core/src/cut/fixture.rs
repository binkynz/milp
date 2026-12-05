//! Provide exact small-program enumeration, dense test models, and arbitrary base proposals in one test fixture module, because every separator unit test verifies validity against exhaustive points.

use std::collections::BTreeMap;
use std::sync::Arc;

use milp_simplex::{bound, row};

use crate::control::{self, work};
use crate::cut;
use crate::cut::separation::state;
use crate::cut::{base, context, exact, families, gomory, separation, settings};
use crate::lp::structure::slots;
use crate::lp::{self, boxes, formulation, vertex};
use crate::model::row as core_row;
use crate::model::{builder, column, level, problem};

#[derive(Clone, Debug)]
pub(crate) struct Enumeration<'a> {
    mixed: &'a Mixed,
    integers: Vec<usize>,
    continuous: Vec<usize>,
}

impl<'a> Enumeration<'a> {
    pub(crate) fn new(mixed: &'a Mixed) -> Enumeration<'a> {
        let (integers, continuous): (Vec<usize>, Vec<usize>) = (0..mixed.columns().len())
            .partition(|slot| {
                mixed.columns().get(*slot).unwrap().2 == column::Integrality::Integer
            });
        assert!(continuous.len() <= 2, "at most two continuous columns");

        Enumeration {
            mixed,
            integers,
            continuous,
        }
    }

    pub(crate) fn cut(&self, cut: &cut::Cut) -> Result<(), String> {
        let terms: Vec<(usize, i128)> = cut
            .terms()
            .iter()
            .map(|(id, value)| (id.slot(), i128::from(*value)))
            .collect();

        self.row(&terms, i128::from(cut.upper()))
            .map_err(|point| format!("{cut:?} cuts off {point}"))
    }

    pub(crate) fn derivation(&self, derivation: &exact::Derivation) -> Result<(), String> {
        let terms: Vec<(usize, i128)> = derivation
            .terms()
            .map(|(id, value)| (id.slot(), value))
            .collect();

        self.row(&terms, derivation.upper())
            .map_err(|point| format!("{derivation:?} cuts off {point}"))
    }

    pub(crate) fn feasible(&self) -> bool {
        self.row(&[], -1).is_err()
    }

    fn row(&self, terms: &[(usize, i128)], upper: i128) -> Result<(), String> {
        let mut dense = vec![0_i128; self.mixed.columns().len()];
        for (slot, value) in terms {
            *dense.get_mut(*slot).unwrap() += *value;
        }

        for assignment in self.assignments() {
            let constraints = self.constraints(&assignment);
            let fixed: i128 = self
                .integers
                .iter()
                .zip(&assignment)
                .map(|(slot, value)| dense.get(*slot).unwrap() * value)
                .sum();
            for (numerators, denominator) in self.vertices(&constraints) {
                let inside = constraints.iter().all(|(coefficients, right)| {
                    Enumeration::dot(coefficients, &numerators) <= right * denominator
                });
                if !inside {
                    continue;
                }
                let free: Vec<i128> = self
                    .continuous
                    .iter()
                    .map(|slot| *dense.get(*slot).unwrap())
                    .collect();
                if fixed * denominator + Enumeration::dot(&free, &numerators) > upper * denominator
                {
                    return Err(format!(
                        "integers {:?} = {assignment:?}, continuous {:?} = {numerators:?} / {denominator}",
                        self.integers, self.continuous
                    ));
                }
            }
        }

        Ok(())
    }

    fn assignments(&self) -> Vec<Vec<i128>> {
        self.integers.iter().fold(vec![Vec::new()], |points, slot| {
            let (lower, upper, _) = *self.mixed.columns().get(*slot).unwrap();
            points
                .iter()
                .flat_map(|point| {
                    (lower..=upper).map(move |value| {
                        let mut longer = point.clone();
                        longer.push(i128::from(value));
                        longer
                    })
                })
                .collect()
        })
    }

    fn constraints(&self, assignment: &[i128]) -> Vec<(Vec<i128>, i128)> {
        let mut constraints = Vec::new();
        for (terms, range) in self.mixed.rows() {
            let fixed: i128 = self
                .integers
                .iter()
                .zip(assignment)
                .map(|(slot, value)| i128::from(*terms.get(*slot).unwrap()) * value)
                .sum();
            let free: Vec<i128> = self
                .continuous
                .iter()
                .map(|slot| i128::from(*terms.get(*slot).unwrap()))
                .collect();
            let negated: Vec<i128> = free.iter().map(|value| -value).collect();
            let (lower, upper) = match range {
                row::Range::AtMost(upper) => (None, Some(*upper)),
                row::Range::AtLeast(lower) => (Some(*lower), None),
                row::Range::Equal(value) => (Some(*value), Some(*value)),
                row::Range::Between(between) => (Some(between.lower()), Some(between.upper())),
            };
            if let Some(upper) = upper {
                constraints.push((free.clone(), i128::from(upper) - fixed));
            }
            if let Some(lower) = lower {
                constraints.push((negated, fixed - i128::from(lower)));
            }
        }
        for (at, slot) in self.continuous.iter().enumerate() {
            let (lower, upper, _) = *self.mixed.columns().get(*slot).unwrap();
            let unit: Vec<i128> = (0..self.continuous.len())
                .map(|other| i128::from(other == at))
                .collect();
            constraints.push((unit.clone(), i128::from(upper)));
            constraints.push((
                unit.iter().map(|value| -value).collect(),
                -i128::from(lower),
            ));
        }

        constraints
    }

    fn vertices(&self, constraints: &[(Vec<i128>, i128)]) -> Vec<(Vec<i128>, i128)> {
        let positive = |numerators: Vec<i128>, denominator: i128| match denominator.signum() {
            -1 => Some((
                numerators.iter().map(|value| -value).collect(),
                -denominator,
            )),
            1 => Some((numerators, denominator)),
            _ => None,
        };
        match self.continuous.len() {
            0 => vec![(Vec::new(), 1)],
            1 => constraints
                .iter()
                .filter_map(|(coefficients, right)| {
                    positive(vec![*right], *coefficients.first().unwrap())
                })
                .collect(),
            _ => constraints
                .iter()
                .enumerate()
                .flat_map(|(at, first)| {
                    constraints
                        .iter()
                        .skip(at + 1)
                        .map(move |second| (first, second))
                })
                .filter_map(|((first, e), (second, f))| {
                    let (&[a, b], &[c, d]) = (first.as_slice(), second.as_slice()) else {
                        return None;
                    };
                    positive(vec![e * d - b * f, a * f - e * c], a * d - b * c)
                })
                .collect(),
        }
    }

    fn dot(left: &[i128], right: &[i128]) -> i128 {
        left.iter().zip(right).map(|(a, b)| a * b).sum()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Mixed {
    columns: Vec<(i64, i64, column::Integrality)>,
    rows: Vec<(Vec<i64>, row::Range)>,
    costs: Vec<i64>,
    free: Vec<(usize, bound::Side)>,
}

impl Mixed {
    pub(crate) fn new(
        columns: Vec<(i64, i64, column::Integrality)>,
        rows: Vec<(Vec<i64>, row::Range)>,
    ) -> Mixed {
        let costs = vec![1; columns.len()];

        Mixed {
            columns,
            rows,
            costs,
            free: Vec::new(),
        }
    }

    pub(crate) fn costed(
        columns: Vec<(i64, i64, column::Integrality)>,
        rows: Vec<(Vec<i64>, row::Range)>,
        costs: Vec<i64>,
    ) -> Mixed {
        Mixed {
            columns,
            rows,
            costs,
            free: Vec::new(),
        }
    }

    pub(crate) fn freed(&self, free: Vec<(usize, bound::Side)>) -> Mixed {
        Mixed {
            free,
            ..self.clone()
        }
    }

    pub(crate) fn columns(&self) -> &[(i64, i64, column::Integrality)] {
        &self.columns
    }

    pub(crate) fn rows(&self) -> &[(Vec<i64>, row::Range)] {
        &self.rows
    }

    pub(crate) fn costs(&self) -> &[i64] {
        &self.costs
    }

    pub(crate) fn problem(&self) -> problem::MipProblem {
        let mut built = builder::Builder::new();
        for (slot, (lower, upper, integrality)) in self.columns.iter().enumerate() {
            let sided = |side: bound::Side, value: i64| match self.free.contains(&(slot, side)) {
                true => column::Side::Free,
                false => column::Side::Finite(value),
            };
            built
                .sided(
                    column::Column::sided(
                        sided(bound::Side::Lower, *lower),
                        sided(bound::Side::Upper, *upper),
                        *integrality,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        for (slot, (terms, range)) in self.rows.iter().enumerate() {
            built
                .row(
                    Mixed::terms(terms),
                    *range,
                    core_row::Origin::Model(core_row::Tag::new(slot as u32)),
                )
                .unwrap();
        }
        for (slot, side) in &self.free {
            let (lower, upper, _) = self.columns.get(*slot).unwrap();
            let range = match side {
                bound::Side::Lower => row::Range::AtLeast(*lower),
                bound::Side::Upper => row::Range::AtMost(*upper),
            };
            built
                .row(
                    vec![(column::Id::new(*slot as u32), 1)],
                    range,
                    core_row::Origin::Model(core_row::Tag::new(self.rows.len() as u32)),
                )
                .unwrap();
        }
        let objective = built
            .objective(
                self.costs
                    .iter()
                    .enumerate()
                    .filter(|(_, cost)| **cost != 0)
                    .map(|(slot, cost)| (column::Id::new(slot as u32), *cost))
                    .collect(),
            )
            .unwrap();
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

        built.build()
    }

    pub(crate) fn lp(&self) -> lp::NodeLp {
        let problem = Arc::new(self.problem());
        lp::NodeLp::new(
            match self.free.is_empty() {
                true => formulation::Formulation::new(problem),
                false => formulation::Formulation::sided(problem),
            }
            .unwrap(),
        )
    }

    pub(crate) fn boxes(lp: &lp::NodeLp) -> boxes::Boxes {
        boxes::Boxes::read(lp, &[]).unwrap()
    }

    pub(crate) fn reaches(&self, terms: &[i64], range: row::Range) -> bool {
        let (low, high) = terms.iter().zip(&self.columns).fold(
            (0_i128, 0_i128),
            |(low, high), (value, (lower, upper, _))| {
                let (at_lower, at_upper) = (
                    i128::from(*value) * i128::from(*lower),
                    i128::from(*value) * i128::from(*upper),
                );
                (low + at_lower.min(at_upper), high + at_lower.max(at_upper))
            },
        );

        match range {
            row::Range::AtMost(upper) => low <= i128::from(upper),
            row::Range::AtLeast(lower) => high >= i128::from(lower),
            row::Range::Equal(value) => low <= i128::from(value) && i128::from(value) <= high,
            row::Range::Between(between) => {
                low <= i128::from(between.upper()) && i128::from(between.lower()) <= high
            }
        }
    }

    fn terms(values: &[i64]) -> Vec<(column::Id, i64)> {
        values
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != 0)
            .map(|(slot, value)| (column::Id::new(slot as u32), *value))
            .collect()
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Proposed {
    recipes: BTreeMap<base::BasePurpose, Vec<base::BaseRecipe>>,
}

impl Proposed {
    pub(crate) fn new(recipes: BTreeMap<base::BasePurpose, Vec<base::BaseRecipe>>) -> Proposed {
        Proposed { recipes }
    }

    pub(crate) fn cuts(&self, mixed: &Mixed, point: &vertex::Vertex) -> Vec<cut::Cut> {
        self.separated(mixed, point)
            .into_iter()
            .flat_map(|found| found.into_cuts())
            .collect()
    }

    pub(crate) fn cuts_with(
        &self,
        mixed: &Mixed,
        point: &vertex::Vertex,
        active: families::Families,
    ) -> Vec<cut::Cut> {
        self.separated_with(mixed, point, active)
            .into_iter()
            .flat_map(|found| found.into_cuts())
            .collect()
    }

    pub(crate) fn separated(
        &self,
        mixed: &Mixed,
        point: &vertex::Vertex,
    ) -> Vec<separation::Separated> {
        self.separated_with(mixed, point, families::Families::of(families::Mode::On))
    }

    pub(crate) fn separated_with(
        &self,
        mixed: &Mixed,
        point: &vertex::Vertex,
        active: families::Families,
    ) -> Vec<separation::Separated> {
        let mut lp = mixed.lp();
        let boxes = Mixed::boxes(&lp);
        let separation = separation::Separation::new(
            lp.formulation(),
            level::Id::new(0),
            &boxes,
            self,
            (
                context::Context::running(active, settings::Settings::default()),
                &mut state::Progress::idle(),
            ),
        )
        .expect("an idle progress never stops");
        let (found, rest) = separation.run(
            separation::Run {
                families: active,
                settings: gomory::settings::Settings::default(),
                boxes: &boxes,
                tableau: &boxes,
                point,
                from: cut::Family::FIRST,
                grain: work::Grain::new(work::Units::new(u64::MAX), work::Units::new(u64::MAX)),
                job: None,
                at: control::Point::RootRound,
                weights: work::Weights::default(),
                cglp: separation::CglpGate::Off,
                allocation: super::scheduler::RoundAllocation::unlimited(),
                gomory_isolation: separation::GomoryIsolation::Apart,
                cglp_allowance: work::Units::new(u64::MAX),
            },
            &mut lp,
            &mut None,
        );
        assert_eq!(rest, None);

        found
    }

    pub(crate) fn all(&self) -> impl Iterator<Item = &base::BaseRecipe> {
        self.recipes.values().flatten()
    }
}

impl base::BaseSource for Proposed {
    fn bases(
        &self,
        purpose: base::BasePurpose,
        _: &problem::MipProblem,
        _: &slots::Slots,
        _: &boxes::Boxes,
        out: &mut Vec<base::BaseRecipe>,
        _: &mut work::Meter,
    ) {
        out.extend(self.recipes.get(&purpose).into_iter().flatten().cloned());
    }

    fn reading(&self) -> base::Reading {
        base::Reading::Own
    }
}
