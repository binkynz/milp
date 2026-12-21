//! Shared test harness, fixtures, random generator, and product-form oracle for factor tests.

use milp_core::index::{self, Key as _};

use crate::factor::{self, route};
use crate::model::{
    self, column, row, {builder, fixture, generator},
};
use crate::policy;
use crate::slot;
use crate::sparse::{self, scattered};

pub(super) struct ProductEta {
    leaving: usize,
    pivot: f64,
    column: Vec<(usize, f64)>,
}

pub(super) struct ProductForm {
    base: factor::Factor,
    etas: Vec<ProductEta>,
    rows: u32,
}

impl ProductForm {
    pub(super) fn new(base: factor::Factor, rows: u32) -> ProductForm {
        ProductForm {
            base,
            etas: Vec::new(),
            rows,
        }
    }

    pub(super) fn ftran(&mut self, rhs: &scattered::Scattered<slot::Row>) -> Vec<f64> {
        let mut result = scattered::Scattered::new(self.rows);
        self.base
            .ftran(rhs, &mut result, route::Purpose::Primal)
            .unwrap();

        let mut x = vec![0.0; self.rows as usize];
        for (position, value) in result.entries() {
            *x.get_mut(position.slot()).unwrap() = value;
        }

        for eta in &self.etas {
            let solved = *x.get(eta.leaving).unwrap() / eta.pivot;
            *x.get_mut(eta.leaving).unwrap() = solved;
            for &(position, value) in &eta.column {
                *x.get_mut(position).unwrap() -= value * solved;
            }
        }
        x
    }

    pub(super) fn btran(&mut self, rhs: &[f64]) -> Vec<f64> {
        let mut x = rhs.to_vec();

        for eta in self.etas.iter().rev() {
            let sum: f64 = eta
                .column
                .iter()
                .map(|&(position, value)| value * x.get(position).unwrap())
                .sum();
            let entry = x.get_mut(eta.leaving).unwrap();
            *entry = (*entry - sum) / eta.pivot;
        }

        let mut scattered = scattered::Scattered::new(self.rows);
        for (slot, &value) in (0_u32..).zip(&x) {
            if value != 0.0 {
                scattered
                    .add(
                        slot::Position::from_slot(slot),
                        value,
                        scattered::Mode::Sparse,
                    )
                    .unwrap();
            }
        }

        let mut result = scattered::Scattered::new(self.rows);
        self.base
            .btran(&scattered, &mut result, route::Purpose::Dual)
            .unwrap();

        let mut y = vec![0.0; self.rows as usize];
        for (row, value) in result.entries() {
            *y.get_mut(row.slot()).unwrap() = value;
        }
        y
    }

    pub(super) fn push(&mut self, leaving: slot::Position, alpha: &[f64]) {
        let leaving = leaving.slot();
        let pivot = *alpha.get(leaving).unwrap();
        let column = alpha
            .iter()
            .enumerate()
            .filter(|&(position, &value)| position != leaving && value != 0.0)
            .map(|(position, &value)| (position, value))
            .collect();

        self.etas.push(ProductEta {
            leaving,
            pivot,
            column,
        });
    }
}

pub(super) const FT_AGREEMENT: f64 = 1e-10;

pub(super) struct Rng(pub(super) u64);

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(super) fn below(&mut self, bound: u32) -> u32 {
        u32::try_from(self.next() % u64::from(bound.max(1))).unwrap()
    }

    pub(super) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
    }
}

pub(super) struct Problem {
    pub(super) name: String,
    pub(super) rows: u32,
    pub(super) structurals: u32,
    pub(super) matrix: sparse::Lines<slot::Row, f64>,
    pub(super) largest: f64,
}

impl Problem {
    pub(super) fn from_model(name: &str, model: &model::Model) -> Problem {
        let unscaled = model.by_column().map(|value| value as f64);
        let mut extremes = vec![(f64::INFINITY, 0.0_f64); model.rows() as usize];
        for column in 0..unscaled.count() {
            for (row, value) in unscaled.line(column).unwrap() {
                let (min, max) = extremes.get_mut(row.slot()).unwrap();
                *min = min.min(value.abs());
                *max = max.max(value.abs());
            }
        }
        let scales: Vec<f64> = extremes
            .iter()
            .map(|&(min, max)| {
                if max == 0.0 {
                    1.0
                } else {
                    2.0_f64.powi(-((min * max).sqrt().log2().round() as i32))
                }
            })
            .collect();
        let matrix = sparse::Lines::from_lines((0..unscaled.count()).map(|column| {
            unscaled
                .line(column)
                .unwrap()
                .map(|(row, value)| (row, value * scales.get(row.slot()).unwrap()))
                .collect::<Vec<_>>()
        }));
        let largest = (0..matrix.count())
            .flat_map(|column| matrix.line(column).unwrap())
            .fold(1.0, |largest: f64, (_, value)| largest.max(value.abs()));

        Problem {
            name: name.to_owned(),
            rows: model.rows(),
            structurals: model.columns(),
            matrix,
            largest,
        }
    }

    pub(super) fn generated() -> Vec<Problem> {
        generator::committed()
            .iter()
            .map(|instance| {
                let model = fixture::model(instance);

                Problem::from_model(&instance.name, &model)
            })
            .collect()
    }

    pub(super) fn var(&self, slot: u32) -> slot::Var {
        slot::Var::from_slot(slot)
    }

    pub(super) fn vars(&self) -> u32 {
        self.structurals + self.rows
    }

    pub(super) fn slack(&self) -> index::Vec<slot::Position, slot::Var> {
        let mut basic = index::Vec::new();
        for row in 0..self.rows {
            basic.push(self.var(self.structurals + row));
        }
        basic
    }

    pub(super) fn factor(&self) -> factor::Factor {
        factor::Factor::new(
            self.rows,
            self.structurals,
            policy::Hypersparsity::On,
            policy::RefactorTrigger::UpdateLimit,
            policy::DenseBump::default(),
        )
    }

    pub(super) fn column(&self, var: slot::Var) -> scattered::Scattered<slot::Row> {
        let mut column = scattered::Scattered::new(self.rows);
        let slot = u32::try_from(var.slot()).unwrap();

        if slot < self.structurals {
            for (row, value) in self.matrix.line(slot).unwrap() {
                column.add(row, value, scattered::Mode::Sparse).unwrap();
            }
        } else {
            column
                .add(
                    slot::Row::from_slot(slot - self.structurals),
                    -1.0,
                    scattered::Mode::Sparse,
                )
                .unwrap();
        }
        column.tidy();
        column
    }

    pub(super) fn dense(&self, var: slot::Var) -> Vec<f64> {
        let mut dense = vec![0.0; self.rows as usize];
        for (row, value) in self.column(var).entries() {
            *dense.get_mut(row.slot()).unwrap() = value;
        }
        dense
    }

    pub(super) fn walk(&self, rng: &mut Rng, steps: u32) -> index::Vec<slot::Position, slot::Var> {
        let mut basic = self.slack();
        let mut factor = self.factor();
        factor.factorise(&mut basic, &self.matrix).unwrap();

        for _ in 0..steps {
            let entering = self.nonbasic(rng, &basic);
            let mut alpha = scattered::Scattered::new(self.rows);
            factor
                .ftran(&self.column(entering), &mut alpha, route::Purpose::Entering)
                .unwrap();
            let Some(leaving) = Problem::leaving(rng, &alpha.entries().collect::<Vec<_>>()) else {
                continue;
            };

            *basic.get_mut(leaving).unwrap() = entering;
            if factor.update(leaving).unwrap().is_some() {
                factor.factorise(&mut basic, &self.matrix).unwrap();
            }
        }

        factor.factorise(&mut basic, &self.matrix).unwrap();
        basic
    }

    pub(super) fn nonbasic(
        &self,
        rng: &mut Rng,
        basic: &index::Vec<slot::Position, slot::Var>,
    ) -> slot::Var {
        let mut in_basis = vec![false; self.vars() as usize];
        for (_, var) in basic.iter() {
            *in_basis.get_mut(var.slot()).unwrap() = true;
        }

        loop {
            let slot = if rng.below(4) == 0 {
                self.structurals + rng.below(self.rows)
            } else {
                rng.below(self.structurals)
            };
            if !in_basis.get(slot as usize).unwrap() {
                return self.var(slot);
            }
        }
    }

    pub(super) fn leaving(
        rng: &mut Rng,
        alpha: &[(slot::Position, f64)],
    ) -> Option<slot::Position> {
        let largest = alpha
            .iter()
            .fold(0.0, |largest: f64, (_, value)| largest.max(value.abs()));
        let stable: Vec<slot::Position> = alpha
            .iter()
            .filter(|(_, value)| value.abs() >= 1e-3 && value.abs() >= 0.1 * largest)
            .map(|&(position, _)| position)
            .collect();

        let chosen = rng.below(u32::try_from(stable.len()).unwrap());
        stable.get(chosen as usize).copied()
    }

    pub(super) fn random_rows(&self, rng: &mut Rng) -> scattered::Scattered<slot::Row> {
        let mut rhs = scattered::Scattered::new(self.rows);
        for _ in 0..=rng.below(4) {
            let row = slot::Row::from_slot(rng.below(self.rows));
            rhs.add(row, rng.unit(), scattered::Mode::Sparse).unwrap();
        }
        rhs.tidy();
        rhs
    }

    pub(super) fn random_positions(&self, rng: &mut Rng) -> Vec<f64> {
        let mut rhs = vec![0.0; self.rows as usize];
        for _ in 0..=rng.below(4) {
            *rhs.get_mut(rng.below(self.rows) as usize).unwrap() += rng.unit();
        }
        rhs
    }

    pub(super) fn primal_residual(
        &self,
        basic: &index::Vec<slot::Position, slot::Var>,
        rhs: &scattered::Scattered<slot::Row>,
        x: &[f64],
    ) -> f64 {
        let mut residual = vec![0.0; self.rows as usize];
        for (row, value) in rhs.entries() {
            *residual.get_mut(row.slot()).unwrap() -= value;
        }
        for ((_, &var), &value) in basic.iter().zip(x) {
            for (row, entry) in self.column(var).entries() {
                *residual.get_mut(row.slot()).unwrap() += entry * value;
            }
        }

        let norm = x.iter().fold(0.0, |norm: f64, value| norm.max(value.abs()));
        residual
            .iter()
            .fold(0.0, |worst: f64, value| worst.max(value.abs()))
            / (1.0 + norm * self.largest)
    }

    pub(super) fn dual_residual(
        &self,
        basic: &index::Vec<slot::Position, slot::Var>,
        rhs: &[f64],
        y: &[f64],
    ) -> f64 {
        let worst = basic
            .iter()
            .zip(rhs)
            .map(|((_, &var), &target)| {
                let product: f64 = self
                    .dense(var)
                    .iter()
                    .zip(y)
                    .map(|(entry, value)| entry * value)
                    .sum();
                (product - target).abs()
            })
            .fold(0.0, f64::max);

        let norm = rhs
            .iter()
            .fold(0.0, |norm: f64, value| norm.max(value.abs()));
        worst / (1.0 + norm)
    }

    pub(super) fn solve(
        &self,
        factor: &mut factor::Factor,
        rhs: &scattered::Scattered<slot::Row>,
    ) -> Vec<f64> {
        let mut result = scattered::Scattered::new(self.rows);
        factor
            .ftran(rhs, &mut result, route::Purpose::Primal)
            .unwrap();

        let mut x = vec![0.0; self.rows as usize];
        for (position, value) in result.entries() {
            *x.get_mut(position.slot()).unwrap() = value;
        }
        x
    }

    pub(super) fn solve_with_route(
        &self,
        factor: &mut factor::Factor,
        rhs: &scattered::Scattered<slot::Row>,
        route: route::Route,
    ) -> Vec<f64> {
        let mut result = scattered::Scattered::new(self.rows);
        factor
            .ftran_with_route(rhs, &mut result, route::Purpose::Primal, route)
            .unwrap();

        let mut x = vec![0.0; self.rows as usize];
        for (position, value) in result.entries() {
            *x.get_mut(position.slot()).unwrap() = value;
        }
        x
    }

    pub(super) fn solve_transposed(&self, factor: &mut factor::Factor, rhs: &[f64]) -> Vec<f64> {
        self.solve_transposed_inner(factor, rhs, None)
    }

    pub(super) fn solve_transposed_with_route(
        &self,
        factor: &mut factor::Factor,
        rhs: &[f64],
        route: route::Route,
    ) -> Vec<f64> {
        self.solve_transposed_inner(factor, rhs, Some(route))
    }

    fn solve_transposed_inner(
        &self,
        factor: &mut factor::Factor,
        rhs: &[f64],
        route: Option<route::Route>,
    ) -> Vec<f64> {
        let mut scattered = scattered::Scattered::new(self.rows);
        for (slot, &value) in (0_u32..).zip(rhs) {
            if value != 0.0 {
                scattered
                    .add(
                        slot::Position::from_slot(slot),
                        value,
                        scattered::Mode::Sparse,
                    )
                    .unwrap();
            }
        }

        let mut result = scattered::Scattered::new(self.rows);
        match route {
            Some(route) => factor
                .btran_with_route(&scattered, &mut result, route::Purpose::Dual, route)
                .unwrap(),
            None => factor
                .btran(&scattered, &mut result, route::Purpose::Dual)
                .unwrap(),
        }

        let mut y = vec![0.0; self.rows as usize];
        for (row, value) in result.entries() {
            *y.get_mut(row.slot()).unwrap() = value;
        }
        y
    }

    pub(super) fn assert_nonsingular(
        &self,
        factor: &mut factor::Factor,
        basic: &index::Vec<slot::Position, slot::Var>,
        rng: &mut Rng,
    ) {
        for _ in 0..10 {
            let rhs = self.random_rows(rng);
            let x = self.solve(factor, &rhs);
            let residual = self.primal_residual(basic, &rhs, &x);
            assert!(
                residual <= policy::AcceptancePolicy::default().residual,
                "{}: FTRAN residual {residual:e}",
                self.name
            );

            let rhs = self.random_positions(rng);
            let y = self.solve_transposed(factor, &rhs);
            let residual = self.dual_residual(basic, &rhs, &y);
            assert!(
                residual <= policy::AcceptancePolicy::default().residual,
                "{}: BTRAN residual {residual:e}",
                self.name
            );
        }
    }
}

pub(super) fn small(columns: &[(i64, i64)], rows: &[&[(usize, i64)]]) -> Problem {
    let mut builder = builder::Builder::new();
    let ids: Vec<column::Id> = columns
        .iter()
        .map(|&(lower, upper)| builder.column(fixture::bounds(lower, upper)).unwrap())
        .collect();

    for line in rows {
        builder
            .row(
                fixture::terms(
                    line.iter()
                        .map(|&(column, value)| (*ids.get(column).unwrap(), value)),
                ),
                row::Range::AtMost(i64::MAX >> 12),
            )
            .unwrap();
    }
    let (builder, _) = builder
        .objective(fixture::terms(ids.iter().map(|&id| (id, 1))))
        .unwrap();

    Problem::from_model("small", &builder.build())
}

pub(super) fn agreement(name: &str, step: u32, ours: &[f64], oracle: &[f64]) {
    let norm = oracle
        .iter()
        .fold(0.0, |norm: f64, value| norm.max(value.abs()));
    let difference = ours
        .iter()
        .zip(oracle)
        .fold(0.0, |worst: f64, (a, b)| worst.max((a - b).abs()));

    assert!(
        difference <= FT_AGREEMENT * (1.0 + norm),
        "{name}: step {step}: FT and product form differ by {difference:e} at norm {norm:e}"
    );
}

pub(super) fn forced_route(density: f64, hypersparsity: policy::Hypersparsity) -> route::Route {
    if density < 0.05 {
        match hypersparsity {
            policy::Hypersparsity::On => route::Route::Reach,
            policy::Hypersparsity::Off => route::Route::Sweep(scattered::Mode::Sparse),
        }
    } else if density < 0.50 {
        match hypersparsity {
            policy::Hypersparsity::On => route::Route::Walk,
            policy::Hypersparsity::Off => route::Route::Sweep(scattered::Mode::Sparse),
        }
    } else {
        route::Route::Sweep(scattered::Mode::Dense)
    }
}

pub(super) fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}
