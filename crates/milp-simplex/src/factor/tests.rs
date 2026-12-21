use std::sync::atomic::{AtomicBool, Ordering};

use crate::factor::{self, policy as factor_policy, route};
use crate::index::{self, Key as _};
use crate::model::{
    self, column, row, {builder, fixture, generator},
};
use crate::policy;
use crate::session;
use crate::slot;
use crate::sparse::{self, scattered};

impl factor::Factor {
    pub(crate) fn factorise(
        &mut self,
        basic: &mut index::Vec<slot::Position, slot::Var>,
        matrix: &sparse::Lines<slot::Row, f64>,
    ) -> Result<factor::Factorised, session::InvariantError> {
        self.factorise_with_cancel(basic, matrix, None)
    }

    pub(crate) fn resumes_as(&self, other: &factor::Factor) -> bool {
        (
            &self.factors,
            self.schedule.policy,
            self.schedule.density,
            self.stats,
        ) == (
            &other.factors,
            other.schedule.policy,
            other.schedule.density,
            other.stats,
        )
    }

    pub(crate) fn threshold(&self) -> f64 {
        self.schedule.policy.threshold()
    }

    pub(crate) fn update_limit(&self) -> u32 {
        self.schedule.policy.limit()
    }

    pub(crate) fn clean_streak(&self) -> u32 {
        self.schedule.policy.clean_streak()
    }

    pub(crate) fn base_threshold(&self) -> f64 {
        self.schedule.policy.base_threshold()
    }

    pub(crate) fn set_update_limit(&mut self, limit: u32) {
        self.schedule.policy.set_limit(limit);
    }

    pub(crate) fn clear_amortised_cost(&mut self) {
        self.schedule.policy.clear_amortised_cost();
    }

    // Scales one pivot of U, so solves with the factor go wrong until the next refactorisation.
    pub(crate) fn corrupt(&mut self, times: f64) -> Result<(), session::InvariantError> {
        self.factors.upper.corrupt(times)
    }
}

struct ProductEta {
    leaving: usize,
    pivot: f64,
    column: Vec<(usize, f64)>,
}

struct ProductForm {
    base: factor::Factor,
    etas: Vec<ProductEta>,
    rows: u32,
}

impl ProductForm {
    fn new(base: factor::Factor, rows: u32) -> ProductForm {
        ProductForm {
            base,
            etas: Vec::new(),
            rows,
        }
    }

    fn ftran(&mut self, rhs: &scattered::Scattered<slot::Row>) -> Vec<f64> {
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

    fn btran(&mut self, rhs: &[f64]) -> Vec<f64> {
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

    fn push(&mut self, leaving: slot::Position, alpha: &[f64]) {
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

// Updates whose solves each see the factor `growth` entries larger than the update before, four
// solves an update, after a factorisation that cost `cost`. Returns the update that asked for a
// rebuild and why.
fn first_rebuild(
    trigger: policy::RefactorTrigger,
    cost: u64,
    growth: usize,
) -> Option<(u32, crate::factor::policy::Reason)> {
    let mut policy = factor_policy::Policy::new(trigger, 100);
    policy.restart(1_000, cost);
    for update in 1..=1_000_u32 {
        for _ in 0..4 {
            policy.solved(1_000 + growth * (update as usize - 1));
        }
        if let Some(reason) = policy.updated(1.0, 1.0, 0) {
            return Some((update, reason));
        }
    }
    None
}

// The update after which (weighted cost + solves) / updates first rises, by brute force in
// floats.
fn lowest(cost: u64, growth: usize) -> u32 {
    let average = |updates: u32| {
        let solves: f64 = (1..=updates)
            .map(|update| 4.0 * (growth * (update as usize - 1)) as f64)
            .sum();
        ((cost * policy::AMORTISED_COST) as f64 + solves) / f64::from(updates)
    };
    (2..)
        .find(|&updates| average(updates) >= average(updates - 1))
        .unwrap()
}

// Each solve with an update costs its growth in entries; the trigger rebuilds once the work per
// update stops falling, never before the update floor and never past the limit.
#[test]
fn the_amortised_trigger_rebuilds_where_the_work_per_update_is_lowest() {
    for (cost, growth) in [(2_000, 10), (10_000, 10), (5_000, 40), (50, 1), (1, 50)] {
        let expected = lowest(cost, growth).max(policy::UPDATE_LIMIT_MIN);
        assert_eq!(
            first_rebuild(policy::RefactorTrigger::Amortised, cost, growth),
            Some((expected, crate::factor::policy::Reason::Amortised)),
            "cost {cost}, growth {growth}"
        );
        assert_eq!(
            first_rebuild(policy::RefactorTrigger::UpdateLimit, cost, growth),
            Some((
                policy::RefactorTrigger::UpdateLimit.limit(0),
                crate::factor::policy::Reason::UpdateLimit
            ))
        );
    }
    // A factor that does not grow costs its solves nothing more, so only the limit rebuilds it.
    assert_eq!(
        first_rebuild(policy::RefactorTrigger::Amortised, 1_000, 0),
        Some((
            policy::RefactorTrigger::UpdateLimit.limit(0),
            crate::factor::policy::Reason::UpdateLimit
        ))
    );
    // A dear factorisation is amortised over more updates than the scaled limit allows.
    assert_eq!(
        first_rebuild(policy::RefactorTrigger::Amortised, 10_000_000_000, 1),
        Some((
            policy::RefactorTrigger::UpdateLimit.limit(0),
            crate::factor::policy::Reason::UpdateLimit
        ))
    );
}

#[test]
fn only_the_amortised_trigger_raises_the_limit_with_the_rows() {
    for rows in [1, 100, 399, 400, 1_000, 4_000, 1_000_000] {
        assert_eq!(
            policy::RefactorTrigger::UpdateLimit.limit(rows),
            policy::RefactorTrigger::UpdateLimit.limit(0)
        );
        let scaled = (rows / 24).clamp(policy::RefactorTrigger::UpdateLimit.limit(0), 400);
        assert_eq!(
            policy::RefactorTrigger::Amortised.limit(rows),
            scaled,
            "{rows}"
        );
    }
    assert_eq!(policy::RefactorTrigger::Amortised.limit(6_000), 250);

    let mut policy = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, 100);
    assert_eq!(
        policy.limit(),
        policy::RefactorTrigger::UpdateLimit.limit(0)
    );
    policy.begin(7_200);
    assert_eq!(policy.limit(), 300);
    policy.halve();
    assert_eq!(policy.limit(), 150);
    policy.begin(7_200);
    assert_eq!(policy.limit(), 300);
}

// A dense block, so that an update grows the factor and the amortised account moves.
fn dense() -> Problem {
    small(
        &[(0, 1), (0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 4), (1, 1), (2, 1), (3, 1)],
            &[(0, 1), (1, 4), (2, 1), (3, 1)],
            &[(0, 1), (1, 1), (2, 4), (3, 1)],
            &[(0, 1), (1, 1), (2, 1), (3, 4)],
        ],
    )
}

// The account counts the pivots' own solves only: a tableau read or a sample leaves the policy
// as it was, a debug check's solves are put back, and a path solve moves it.
#[test]
fn only_the_paths_solves_move_the_amortised_account() {
    let problem = dense();
    let mut basic = problem.slack();
    let mut factor = factor::Factor::new(
        problem.rows,
        problem.structurals,
        policy::Hypersparsity::On,
        policy::RefactorTrigger::Amortised,
        policy::DenseBump::default(),
    );
    factor.factorise(&mut basic, &problem.matrix).unwrap();
    for column in 0..2 {
        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(problem.var(column)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();
        factor.update(slot::Position::from_slot(column)).unwrap();
    }

    let mut unit = scattered::Scattered::new(problem.rows);
    unit.add(slot::Position::from_slot(0), 1.0, scattered::Mode::Sparse)
        .unwrap();
    let mut rho = scattered::Scattered::new(problem.rows);
    let before = factor.schedule.policy;
    for purpose in [route::Purpose::Tableau, route::Purpose::Sample] {
        factor.btran(&unit, &mut rho, purpose).unwrap();
        assert_eq!(factor.schedule.policy, before, "{purpose:?}");
    }
    let observed = factor.observed();
    factor.btran(&unit, &mut rho, route::Purpose::Unit).unwrap();
    assert_ne!(factor.schedule.policy, before);
    factor.restore(observed);
    assert_eq!(factor.schedule.policy, before);
}

const FT_AGREEMENT: f64 = 1e-10;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u32) -> u32 {
        u32::try_from(self.next() % u64::from(bound.max(1))).unwrap()
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0
    }
}

struct Problem {
    name: String,
    rows: u32,
    structurals: u32,
    matrix: sparse::Lines<slot::Row, f64>,
    largest: f64,
}

impl Problem {
    fn from_model(name: &str, model: &model::Model) -> Problem {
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

    fn generated() -> Vec<Problem> {
        generator::committed()
            .iter()
            .map(|instance| {
                let model = fixture::model(instance);

                Problem::from_model(&instance.name, &model)
            })
            .collect()
    }

    fn var(&self, slot: u32) -> slot::Var {
        slot::Var::from_slot(slot)
    }

    fn vars(&self) -> u32 {
        self.structurals + self.rows
    }

    fn slack(&self) -> index::Vec<slot::Position, slot::Var> {
        let mut basic = index::Vec::new();
        for row in 0..self.rows {
            basic.push(self.var(self.structurals + row));
        }
        basic
    }

    fn factor(&self) -> factor::Factor {
        factor::Factor::new(
            self.rows,
            self.structurals,
            policy::Hypersparsity::On,
            policy::RefactorTrigger::UpdateLimit,
            policy::DenseBump::default(),
        )
    }

    fn column(&self, var: slot::Var) -> scattered::Scattered<slot::Row> {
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

    fn dense(&self, var: slot::Var) -> Vec<f64> {
        let mut dense = vec![0.0; self.rows as usize];
        for (row, value) in self.column(var).entries() {
            *dense.get_mut(row.slot()).unwrap() = value;
        }
        dense
    }

    fn walk(&self, rng: &mut Rng, steps: u32) -> index::Vec<slot::Position, slot::Var> {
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

    fn nonbasic(&self, rng: &mut Rng, basic: &index::Vec<slot::Position, slot::Var>) -> slot::Var {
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

    fn leaving(rng: &mut Rng, alpha: &[(slot::Position, f64)]) -> Option<slot::Position> {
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

    fn random_rows(&self, rng: &mut Rng) -> scattered::Scattered<slot::Row> {
        let mut rhs = scattered::Scattered::new(self.rows);
        for _ in 0..=rng.below(4) {
            let row = slot::Row::from_slot(rng.below(self.rows));
            rhs.add(row, rng.unit(), scattered::Mode::Sparse).unwrap();
        }
        rhs.tidy();
        rhs
    }

    fn random_positions(&self, rng: &mut Rng) -> Vec<f64> {
        let mut rhs = vec![0.0; self.rows as usize];
        for _ in 0..=rng.below(4) {
            *rhs.get_mut(rng.below(self.rows) as usize).unwrap() += rng.unit();
        }
        rhs
    }

    fn primal_residual(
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

    fn dual_residual(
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

    fn solve(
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

    fn solve_with_route(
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

    fn solve_transposed(&self, factor: &mut factor::Factor, rhs: &[f64]) -> Vec<f64> {
        self.solve_transposed_inner(factor, rhs, None)
    }

    fn solve_transposed_with_route(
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

    fn assert_nonsingular(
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

fn small(columns: &[(i64, i64)], rows: &[&[(usize, i64)]]) -> Problem {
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

fn agreement(name: &str, step: u32, ours: &[f64], oracle: &[f64]) {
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

#[test]
fn generator_instances_are_available() {
    let generated = Problem::generated();

    assert!(generated.len() >= 10);
    assert_eq!(generated.len(), generator::committed().len());
}

#[test]
fn forrest_tomlin_agrees_with_product_form() {
    for (seed, problem) in (1_u64..).zip(Problem::generated()) {
        let mut rng = Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows / 2);
        let mut ours = problem.factor();
        assert_eq!(
            ours.factorise(&mut basic, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );

        let mut base = problem.factor();
        let mut copy = basic.clone();
        base.factorise(&mut copy, &problem.matrix).unwrap();
        let mut oracle = ProductForm::new(base, problem.rows);

        let mut updates = 0;
        let mut refactors = 0;
        for step in 0..80 {
            let entering = problem.nonbasic(&mut rng, &basic);
            let column = problem.column(entering);
            let mut alpha = scattered::Scattered::new(problem.rows);
            ours.ftran(&column, &mut alpha, route::Purpose::Entering)
                .unwrap();

            let reference = oracle.ftran(&column);
            let dense: Vec<f64> = (0..problem.rows)
                .map(|slot| alpha.value(slot::Position::from_slot(slot)).unwrap())
                .collect();
            agreement(&problem.name, step, &dense, &reference);

            let pairs: Vec<(slot::Position, f64)> = (0_u32..)
                .zip(&reference)
                .filter(|&(_, &value)| value != 0.0)
                .map(|(slot, &value)| (slot::Position::from_slot(slot), value))
                .collect();
            let Some(leaving) = Problem::leaving(&mut rng, &pairs) else {
                continue;
            };

            let reason = ours.update(leaving).unwrap();
            *basic.get_mut(leaving).unwrap() = entering;
            updates += 1;
            let fill = (ours.factors.upper.nonzeros() + ours.factors.update.nonzeros()) as f64;
            let grown = fill > policy::FILL_GROWTH * ours.schedule.policy.factorised() as f64;
            assert!(
                matches!(
                    (reason, grown),
                    (None, false)
                        | (Some(crate::factor::policy::Reason::SmallDiagonal), _)
                        | (Some(crate::factor::policy::Reason::FillGrowth), true)
                ),
                "{}: step {step}: {reason:?} at fill {fill}",
                problem.name
            );
            if reason.is_some() {
                refactors += 1;
                assert_eq!(
                    ours.factorise(&mut basic, &problem.matrix).unwrap(),
                    factor::Factorised::Complete,
                    "{}",
                    problem.name
                );
                let mut base = problem.factor();
                base.factorise(&mut basic.clone(), &problem.matrix).unwrap();
                oracle = ProductForm::new(base, problem.rows);
            } else {
                oracle.push(leaving, &reference);
            }

            for _ in 0..3 {
                let rhs = problem.random_rows(&mut rng);
                let x = problem.solve(&mut ours, &rhs);
                agreement(&problem.name, step, &x, &oracle.ftran(&rhs));

                let rhs = problem.random_positions(&mut rng);
                let y = problem.solve_transposed(&mut ours, &rhs);
                agreement(&problem.name, step, &y, &oracle.btran(&rhs));
            }
        }

        assert!(updates >= 20, "{}: only {updates} updates", problem.name);
        assert!(refactors <= 4, "{}: {refactors} rebuilds", problem.name);
        problem.assert_nonsingular(&mut ours, &basic, &mut rng);
    }
}

#[test]
fn residuals_on_generator_bases() {
    for (seed, problem) in (100_u64..).zip(Problem::generated()) {
        let mut rng = Rng(seed);
        let basic = problem.walk(&mut rng, problem.rows);
        let structurals = basic
            .iter()
            .filter(|&(_, var)| var.slot() < problem.structurals as usize)
            .count();
        assert!(
            structurals > 0,
            "{}: walk left the slack basis",
            problem.name
        );

        let mut factor = problem.factor();
        let mut copy = basic.clone();
        assert_eq!(
            factor.factorise(&mut copy, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );
        problem.assert_nonsingular(&mut factor, &basic, &mut rng);
    }
}

// Reached, swept sparse and swept dense, every solve gives the same bits.
#[test]
fn every_route_agrees_bitwise() {
    for (seed, problem) in (7_u64..).zip(Problem::generated().into_iter().take(4)) {
        let mut rng = Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows);
        let mut factor = problem.factor();
        factor.factorise(&mut basic, &problem.matrix).unwrap();
        for _ in 0..problem.rows / 2 {
            let entering = problem.nonbasic(&mut rng, &basic);
            let mut alpha = scattered::Scattered::new(problem.rows);
            factor
                .ftran(
                    &problem.column(entering),
                    &mut alpha,
                    route::Purpose::Entering,
                )
                .unwrap();
            let entries: Vec<_> = alpha.entries().collect();
            let Some(leaving) = Problem::leaving(&mut rng, &entries) else {
                continue;
            };
            *basic.get_mut(leaving).unwrap() = entering;
            if factor.update(leaving).unwrap().is_some() {
                factor.factorise(&mut basic, &problem.matrix).unwrap();
            }
        }
        let densities = [0.0, 0.2, 1.0];

        for _ in 0..20 {
            let rhs = problem.random_rows(&mut rng);
            let solved: Vec<Vec<u64>> = densities
                .iter()
                .map(|&density| {
                    let route = forced_route(density, policy::Hypersparsity::On);
                    bits(&problem.solve_with_route(&mut factor, &rhs, route))
                })
                .collect();
            assert!(
                solved.windows(2).all(|pair| pair.first() == pair.last()),
                "{}",
                problem.name
            );

            let rhs = problem.random_positions(&mut rng);
            let solved: Vec<Vec<u64>> = densities
                .iter()
                .map(|&density| {
                    let route = forced_route(density, policy::Hypersparsity::On);
                    bits(&problem.solve_transposed_with_route(&mut factor, &rhs, route))
                })
                .collect();
            assert!(
                solved.windows(2).all(|pair| pair.first() == pair.last()),
                "{}",
                problem.name
            );
        }
    }
}

// The same on right-hand sides holding a tenth to a third of the rows, after enough updates to
// leave a file of row etas: the walk through the rows the pattern holds (density 0.2) gives the
// bits of the reached route, of the sparse sweep over every pivot (density 0.2 with the
// hypersparse routes off) and of the dense sweep, and reads less than the sparse sweep.
#[test]
fn every_route_agrees_bitwise_on_denser_right_hand_sides() {
    let (mut walked, mut swept) = (0, 0);
    for (seed, problem) in (31_u64..).zip(Problem::generated().into_iter().take(4)) {
        let mut rng = Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows);
        let mut factor = problem.factor();
        factor.factorise(&mut basic, &problem.matrix).unwrap();
        for _ in 0..problem.rows.min(60) {
            let entering = problem.nonbasic(&mut rng, &basic);
            let mut alpha = scattered::Scattered::new(problem.rows);
            factor
                .ftran(
                    &problem.column(entering),
                    &mut alpha,
                    route::Purpose::Entering,
                )
                .unwrap();
            let entries: Vec<_> = alpha.entries().collect();
            let Some(leaving) = Problem::leaving(&mut rng, &entries) else {
                continue;
            };
            *basic.get_mut(leaving).unwrap() = entering;
            if factor.update(leaving).unwrap().is_some() {
                factor.factorise(&mut basic, &problem.matrix).unwrap();
            }
        }

        for share in [10, 3] {
            let mut rhs = scattered::Scattered::new(problem.rows);
            let mut dense = vec![0.0; problem.rows as usize];
            for _ in 0..problem.rows / share {
                let slot = rng.below(problem.rows);
                let value = rng.unit();
                rhs.add(slot::Row::from_slot(slot), value, scattered::Mode::Sparse)
                    .unwrap();
                *dense.get_mut(slot as usize).unwrap() += value;
            }
            rhs.tidy();

            for transposed in [false, true] {
                factor.take_touched();
                let solved: Vec<(Vec<u64>, u64)> = [
                    (policy::Hypersparsity::On, 0.0),
                    (policy::Hypersparsity::On, 0.2),
                    (policy::Hypersparsity::Off, 0.2),
                    (policy::Hypersparsity::On, 1.0),
                ]
                .iter()
                .map(|&(hypersparsity, density)| {
                    let route = forced_route(density, hypersparsity);
                    let values = if transposed {
                        problem.solve_transposed_with_route(&mut factor, &dense, route)
                    } else {
                        problem.solve_with_route(&mut factor, &rhs, route)
                    };
                    let touched = factor.take_touched();
                    (bits(&values), touched.linear.ftran + touched.linear.btran)
                })
                .collect();
                assert!(
                    solved
                        .windows(2)
                        .all(|pair| pair.first().unwrap().0 == pair.last().unwrap().0),
                    "{} share {share} transposed {transposed}",
                    problem.name
                );
                walked += solved.get(1).unwrap().1;
                swept += solved.get(2).unwrap().1;
            }
        }
    }
    assert!(walked < swept, "{walked} against {swept}");
}

fn forced_route(density: f64, hypersparsity: policy::Hypersparsity) -> route::Route {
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

// A sparse right-hand side reaches few pivots: the reached route, and the sweep that walks only
// the rows its pattern holds, touch fewer entries than a dense sweep over every pivot.
#[test]
fn reaching_and_walking_touch_less_than_sweeping_on_a_sparse_right_hand_side() {
    let problem = Problem::generated().into_iter().last().unwrap();
    let mut rng = Rng(11);
    let mut basic = problem.walk(&mut rng, problem.rows);
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();
    let rhs = problem.random_rows(&mut rng);
    factor.take_touched();

    let mut touched = |density: f64| {
        let route = forced_route(density, policy::Hypersparsity::On);
        problem.solve_with_route(&mut factor, &rhs, route);
        factor.take_touched().linear.ftran
    };
    let reached = touched(0.0);
    let walked = touched(0.2);
    let swept = touched(1.0);

    assert!(reached < swept, "{reached} against {swept}");
    assert!(walked < swept, "{walked} against {swept}");
}

// Blocks of three rows, each holding a row singleton far below its column's largest entry: no
// threshold accepts it until the rest of its block is eliminated. Without parking, every
// elimination step rescanned every such row, so the scans grew with the square of the blocks.
fn rejected_singletons(blocks: u32) -> Problem {
    let structurals = 3 * blocks;
    let lines = (0..structurals).map(|column| {
        let (block, within) = (column / 3, column % 3);
        let row = |offset: u32| slot::Row::from_slot(3 * block + offset);
        match within {
            0 => vec![(row(0), 1e-3), (row(1), 1.0), (row(2), 1.0)],
            1 => vec![(row(1), 1.0), (row(2), 2.0)],
            _ => vec![(row(1), 1.0), (row(2), 1.0)],
        }
    });

    Problem {
        name: format!("rejected singletons x{blocks}"),
        rows: structurals,
        structurals,
        matrix: sparse::Lines::from_lines(lines),
        largest: 2.0,
    }
}

// Blocks of four rows, each with a rejected row that holds small entries in its own block's
// first column and in one column every block shares, whose large entries sit in a dense tail
// pivoted last. Each rejected row is tested against that long column's maximum, and each one
// pivoted takes an entry out of it, yet its maximum stays put: reading the column again for
// every test, or releasing every row parked in it on every such pivot, grows with the square of
// the blocks.
fn rejected_rows_sharing_a_column(blocks: u32) -> Problem {
    const TAIL: u32 = 5;
    let shared = 4 * blocks;
    let tail = |offset: u32| slot::Row::from_slot(shared + offset);
    let dense =
        |column: u32| (0..TAIL).map(move |row| (tail(row), if row == column { 2.0 } else { 1.0 }));
    let lines = (0..shared + TAIL).map(|column| {
        let (block, within) = (column / 4, column % 4);
        let row = |offset: u32| slot::Row::from_slot(4 * block + offset);

        if column >= shared {
            let rejected = (0..blocks)
                .filter(|_| column == shared)
                .map(|block| (slot::Row::from_slot(4 * block), 1e-3));
            return rejected.chain(dense(column - shared)).collect::<Vec<_>>();
        }
        match within {
            0 => vec![(row(0), 1e-3), (row(1), 1.0), (row(2), 1.0), (row(3), 1.0)],
            _ => (1..4)
                .map(|offset| (row(offset), if offset == within { 2.0 } else { 1.0 }))
                .collect(),
        }
    });

    Problem {
        name: format!("rejected rows sharing a column x{blocks}"),
        rows: shared + TAIL,
        structurals: shared + TAIL,
        matrix: sparse::Lines::from_lines(lines),
        largest: 2.0,
    }
}

#[test]
fn kernel_scans_grow_linearly_with_rows_its_threshold_rejects() {
    for build in [rejected_singletons, rejected_rows_sharing_a_column] {
        kernel_scans_grow_linearly(build);
    }
}

fn kernel_scans_grow_linearly(build: fn(u32) -> Problem) {
    let scans = |blocks: u32| {
        let problem = build(blocks);
        let mut basic = index::Vec::new();
        for column in 0..problem.structurals {
            basic.push(problem.var(column));
        }
        let mut factor = problem.factor();
        factor.schedule.policy.raise();

        assert_eq!(
            factor.factorise(&mut basic, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );
        problem.assert_nonsingular(&mut factor, &basic, &mut Rng(3));
        factor.take_touched().linear.kernel
    };
    let small = scans(100);
    let large = scans(400);

    assert!(small > 0);
    assert!(
        large <= 5 * small,
        "{}: {small} scans for 100 blocks, {large} for 400",
        build(1).name
    );
}

// A raise for a test solve that missed lasts one factorisation; one for failed residuals or a
// pivot mismatch lasts the solve.
#[test]
fn a_raise_once_lasts_until_the_threshold_settles() {
    let mut factor = factor::Factor::new(
        1,
        1,
        policy::Hypersparsity::On,
        policy::RefactorTrigger::default(),
        policy::DenseBump::default(),
    );

    factor.raise_threshold_once();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[1]);
    factor.settle_threshold();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[0]);

    factor.raise_threshold();
    factor.raise_threshold_once();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[2]);
    factor.settle_threshold();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[1]);

    factor.begin();
    assert_eq!(factor.threshold(), policy::LU_THRESHOLDS[0]);
}

#[test]
fn factors_are_bit_identical_across_runs() {
    for (seed, problem) in (200_u64..).zip(Problem::generated()) {
        let mut rng = Rng(seed);
        let basic = problem.walk(&mut rng, problem.rows);
        let mut first = problem.factor();
        let mut second = problem.factor();
        let mut first_basic = basic.clone();
        let mut second_basic = basic.clone();

        first.factorise(&mut first_basic, &problem.matrix).unwrap();
        second
            .factorise(&mut second_basic, &problem.matrix)
            .unwrap();
        assert_eq!(first, second, "{}", problem.name);

        let mut again = second.clone();
        again.factorise(&mut second_basic, &problem.matrix).unwrap();
        assert_eq!(first.factors.upper, again.factors.upper, "{}", problem.name);
        assert_eq!(first.factors.lower, again.factors.lower, "{}", problem.name);

        for _ in 0..5 {
            let rhs = problem.random_rows(&mut rng);
            let a = problem.solve(&mut first, &rhs);
            let b = problem.solve(&mut second, &rhs);
            assert_eq!(bits(&a), bits(&b), "{}", problem.name);
        }
    }
}

#[test]
fn duplicate_columns_are_repaired() {
    let problem = small(
        &[(0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 1), (1, 1), (2, 1)],
            &[(0, 2), (1, 2), (2, -1)],
            &[(0, 1), (1, 1)],
        ],
    );
    let mut basic = index::Vec::new();
    basic.push(problem.var(0));
    basic.push(problem.var(1));
    basic.push(problem.var(problem.structurals + 2));

    let mut factor = problem.factor();
    let factor::Factorised::Repaired { replacements } =
        factor.factorise(&mut basic, &problem.matrix).unwrap()
    else {
        panic!("duplicate columns factorised as complete");
    };

    assert_eq!(
        replacements,
        vec![(slot::Position::from_slot(1), problem.var(1))]
    );
    assert_eq!(
        basic.values(),
        &[
            problem.var(0),
            problem.var(problem.structurals + 1),
            problem.var(problem.structurals + 2),
        ]
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(3));
}

#[test]
fn column_emptied_by_logicals_is_repaired() {
    let problem = small(&[(0, 1), (0, 1)], &[&[(0, 1)], &[(1, 1)]]);
    let mut basic = index::Vec::new();
    basic.push(problem.var(problem.structurals));
    basic.push(problem.var(0));

    let mut factor = problem.factor();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Repaired {
            replacements: vec![(slot::Position::from_slot(1), problem.var(0))],
        }
    );
    assert_eq!(
        basic.get(slot::Position::from_slot(1)),
        Some(&problem.var(problem.structurals + 1))
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(4));
}

#[test]
fn rank_one_block_is_repaired_twice() {
    let problem = small(
        &[(0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 1), (1, 2), (2, 3)],
            &[(0, 1), (1, 2), (2, 3)],
            &[(0, 1), (1, 2), (2, 3)],
        ],
    );
    let mut basic = index::Vec::new();
    for column in 0..3 {
        basic.push(problem.var(column));
    }

    let mut factor = problem.factor();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Repaired {
            replacements: vec![
                (slot::Position::from_slot(1), problem.var(1)),
                (slot::Position::from_slot(2), problem.var(2)),
            ],
        }
    );
    assert_eq!(
        basic.values(),
        &[
            problem.var(0),
            problem.var(problem.structurals + 1),
            problem.var(problem.structurals + 2),
        ]
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(5));
}

#[test]
fn duplicated_generator_column_is_repaired() {
    let generated = Problem::generated();
    let mut repaired = 0;

    for (seed, problem) in (300_u64..).zip(&generated) {
        let mut rng = Rng(seed);
        let mut basic = problem.walk(&mut rng, problem.rows);
        let structural = basic
            .iter()
            .find(|&(_, var)| var.slot() < problem.structurals as usize)
            .map_or(problem.var(0), |(_, &var)| var);
        let others: Vec<slot::Position> = basic
            .iter()
            .filter(|&(_, &var)| var != structural)
            .map(|(position, _)| position)
            .collect();
        let copies = if others.len() == basic.count() as usize {
            2
        } else {
            1
        };
        assert!(others.len() >= copies, "{}: too few rows", problem.name);
        for &position in others.iter().take(copies) {
            *basic.get_mut(position).unwrap() = structural;
        }

        let mut factor = problem.factor();
        let outcome = factor.factorise(&mut basic, &problem.matrix).unwrap();
        assert!(
            matches!(
                outcome,
                factor::Factorised::Repaired { ref replacements } if !replacements.is_empty()
            ),
            "{}: {outcome:?}",
            problem.name
        );
        problem.assert_nonsingular(&mut factor, &basic, &mut rng);
        repaired += 1;
    }

    assert_eq!(repaired, generated.len());
}

#[test]
fn update_without_a_kept_spike_is_an_invariant_error() {
    let problem = small(&[(0, 1)], &[&[(0, 1)]]);
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut alpha = scattered::Scattered::new(problem.rows);
    factor
        .ftran(
            &problem.column(problem.var(0)),
            &mut alpha,
            route::Purpose::Primal,
        )
        .unwrap();
    assert!(factor.update(slot::Position::from_slot(0),).is_err());
}

#[test]
fn small_diagonal_asks_for_a_rebuild() {
    let problem = small(&[(0, 1), (0, 1)], &[&[(0, 1), (1, 1)], &[(0, 1), (1, 1)]]);
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut alpha = scattered::Scattered::new(problem.rows);
    factor
        .ftran(
            &problem.column(problem.var(0)),
            &mut alpha,
            route::Purpose::Entering,
        )
        .unwrap();
    assert_eq!(factor.update(slot::Position::from_slot(0),).unwrap(), None);

    factor
        .ftran(
            &problem.column(problem.var(1)),
            &mut alpha,
            route::Purpose::Entering,
        )
        .unwrap();
    assert_eq!(
        factor.update(slot::Position::from_slot(1),).unwrap(),
        Some(crate::factor::policy::Reason::SmallDiagonal)
    );
}

#[test]
fn discard_keeps_an_earlier_kept_spike() {
    let problem = small(&[(0, 1), (0, 1)], &[&[(0, 2), (1, 1)], &[(0, 1), (1, 3)]]);
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();
    let mut oracle = ProductForm::new(factor.clone(), problem.rows);

    let entering = problem.var(0);
    let column = problem.column(entering);
    let mut alpha = scattered::Scattered::new(problem.rows);
    factor
        .ftran(&column, &mut alpha, route::Purpose::Entering)
        .unwrap();
    let reference = oracle.ftran(&column);

    let mut other = scattered::Scattered::new(problem.rows);
    factor
        .ftran(
            &problem.column(problem.var(1)),
            &mut other,
            route::Purpose::Primal,
        )
        .unwrap();

    let leaving = slot::Position::from_slot(0);
    assert_eq!(factor.update(leaving).unwrap(), None);
    *basic.get_mut(leaving).unwrap() = entering;
    oracle.push(leaving, &reference);

    let mut rng = Rng(6);
    for step in 0..5 {
        let rhs = problem.random_rows(&mut rng);
        let x = problem.solve(&mut factor, &rhs);
        agreement(&problem.name, step, &x, &oracle.ftran(&rhs));

        let rhs = problem.random_positions(&mut rng);
        let y = problem.solve_transposed(&mut factor, &rhs);
        agreement(&problem.name, step, &y, &oracle.btran(&rhs));
    }
    problem.assert_nonsingular(&mut factor, &basic, &mut rng);
}

#[test]
fn threshold_defers_a_small_row_singleton() {
    let problem = small(
        &[(0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 1)],
            &[(0, 1_000_000), (1, 1), (2, 1)],
            &[(0, 1_000_000), (1, 1), (2, 2)],
        ],
    );
    let mut basic = index::Vec::new();
    for column in 0..3 {
        basic.push(problem.var(column));
    }

    let mut factor = problem.factor();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Complete
    );
    assert_ne!(factor.factors.upper.rank(slot::Row::from_slot(0)), Some(0));
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(8));
}

#[test]
fn small_diagonal_is_relative_to_the_spike() {
    let reason = |pivot: i64| {
        let problem = small(
            &[(0, 1), (0, 1)],
            &[&[(0, pivot), (1, 1)], &[(0, pivot - 1), (1, 1)]],
        );
        let mut basic = problem.slack();
        let mut factor = problem.factor();
        factor.factorise(&mut basic, &problem.matrix).unwrap();

        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(problem.var(0)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();
        assert_eq!(factor.update(slot::Position::from_slot(0),).unwrap(), None);

        factor
            .ftran(
                &problem.column(problem.var(1)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();
        factor.update(slot::Position::from_slot(1)).unwrap()
    };

    assert_eq!(
        reason(1_000_000_000_000),
        Some(crate::factor::policy::Reason::SmallDiagonal)
    );
    assert_eq!(
        reason(1_100_000_000),
        Some(crate::factor::policy::Reason::SmallDiagonal)
    );
    assert_eq!(reason(900_000_000), None);
}

#[test]
fn update_limit_asks_for_a_rebuild() {
    let problem = small(&[(0, 1)], &[&[(0, 1)]]);
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    for update in 1..=policy::RefactorTrigger::UpdateLimit.limit(0) {
        let entering = problem.var(update % 2);
        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(entering),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();

        let expected = (update == policy::RefactorTrigger::UpdateLimit.limit(0))
            .then_some(crate::factor::policy::Reason::UpdateLimit);
        assert_eq!(
            factor.update(slot::Position::from_slot(0),).unwrap(),
            expected,
            "update {update}"
        );
    }
}

#[test]
fn fill_growth_asks_for_a_rebuild() {
    let problem = small(
        &[(0, 1), (0, 1), (0, 1), (0, 1)],
        &[
            &[(0, 4), (1, 1), (2, 1), (3, 1)],
            &[(0, 1), (1, 4), (2, 1), (3, 1)],
            &[(0, 1), (1, 1), (2, 4), (3, 1)],
            &[(0, 1), (1, 1), (2, 1), (3, 4)],
        ],
    );
    let mut basic = problem.slack();
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut grown = 0;
    for column in 0..problem.structurals {
        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(problem.var(column)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();

        let reason = factor.update(slot::Position::from_slot(column)).unwrap();
        let fill = (factor.factors.upper.nonzeros() + factor.factors.update.nonzeros()) as f64;
        let expected = (fill > policy::FILL_GROWTH * factor.schedule.policy.factorised() as f64)
            .then_some(crate::factor::policy::Reason::FillGrowth);
        assert_eq!(reason, expected, "column {column} at fill {fill}");
        grown += usize::from(reason.is_some());
    }

    assert!(grown > 0);
}

#[test]
fn forrest_tomlin_replace_deduplicates_overlapping_rows_and_preserves_solves() {
    // 6x6 dense upper-triangular matrix so leaving rows touch shared downstream columns
    // and multiple Forrest-Tomlin replacements hit the same `after` positions.
    let problem = small(
        &[(0, 1); 12],
        &[
            &[
                (0, 10),
                (1, 2),
                (2, 1),
                (3, 1),
                (4, 1),
                (5, 1),
                (6, 3),
                (7, 1),
            ],
            &[(1, 10), (2, 3), (3, 1), (4, 2), (5, 1), (7, 2), (8, 1)],
            &[(2, 10), (3, 2), (4, 1), (5, 2), (8, 3), (9, 1)],
            &[(3, 10), (4, 3), (5, 1), (9, 2), (10, 1)],
            &[(4, 10), (5, 2), (10, 3), (11, 1)],
            &[(5, 10), (6, 1), (7, 1), (8, 1), (9, 1), (10, 1), (11, 4)],
        ],
    );
    let mut basic = problem.slack();
    for slot in 0..6 {
        *basic.get_mut(slot::Position::from_slot(slot)).unwrap() = problem.var(slot);
    }
    let mut factor = problem.factor();
    factor.factorise(&mut basic, &problem.matrix).unwrap();

    let mut rng = Rng(17);
    for (position, entering) in [(0, 6), (2, 7), (1, 8), (3, 9)] {
        let mut alpha = scattered::Scattered::new(problem.rows);
        factor
            .ftran(
                &problem.column(problem.var(entering)),
                &mut alpha,
                route::Purpose::Entering,
            )
            .unwrap();
        let pos = slot::Position::from_slot(position);
        *basic.get_mut(pos).unwrap() = problem.var(entering);
        factor.update(pos).unwrap();
        problem.assert_nonsingular(&mut factor, &basic, &mut rng);
    }
}

#[test]
fn row_etas_sparse_index_matches_dense_sweep_past_512() {
    let rows = 640_u32;
    let mut etas = super::eta::Etas::new();
    let mut rng = Rng(99);
    for step in 0..720_u32 {
        let pivot = slot::Row::from_slot((step * 7) % rows);
        let r1 = slot::Row::from_slot((step * 11 + 3) % rows);
        let r2 = slot::Row::from_slot((step * 19 + 5) % rows);
        if r1 != pivot {
            etas.push(r1, rng.unit());
        }
        if r2 != pivot && r2 != r1 {
            etas.push(r2, rng.unit());
        }
        etas.finish(pivot).unwrap();
    }

    for count in [3_u32, 32] {
        let mut rhs = scattered::Scattered::new(rows);
        for _ in 0..count {
            let slot = rng.below(rows);
            rhs.add(
                slot::Row::from_slot(slot),
                rng.unit(),
                scattered::Mode::Sparse,
            )
            .unwrap();
        }
        rhs.tidy();

        let mut ftran_indexed = rhs.clone();
        etas.ftran_row(&mut ftran_indexed, scattered::Mode::Sparse)
            .unwrap();
        let mut ftran_dense = rhs.clone();
        etas.ftran_row(&mut ftran_dense, scattered::Mode::Dense)
            .unwrap();
        assert_eq!(bits(ftran_indexed.values()), bits(ftran_dense.values()));

        let mut btran_indexed = rhs.clone();
        etas.btran_row(&mut btran_indexed, scattered::Mode::Sparse)
            .unwrap();
        let mut btran_dense = rhs.clone();
        etas.btran_row(&mut btran_dense, scattered::Mode::Dense)
            .unwrap();
        assert_eq!(bits(btran_indexed.values()), bits(btran_dense.values()));
    }
}

#[test]
fn dense_trailing_block_lu_solves_and_repairs_singular() {
    let n = 20_u32;
    let dense_cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let diag = if r == c { 25.0 } else { 0.0 };
                    let off = 1.0 + f64::from((r * 7 + c * 3) % 5) * 0.25;
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = Problem {
        name: "dense20".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(dense_cols),
        largest: 30.0,
    };
    let mut factor = problem.factor();
    let mut basic: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Complete
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(11));

    let singular_cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let c_eff = if c == n - 1 { 0 } else { c };
                    let diag = if r == c_eff { 25.0 } else { 0.0 };
                    let off = 1.0 + f64::from((r * 7 + c_eff * 3) % 5) * 0.25;
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let sing = Problem {
        name: "dense20_sing".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(singular_cols),
        largest: 30.0,
    };
    let mut sing_factor = sing.factor();
    let mut sing_basic: index::Vec<slot::Position, slot::Var> =
        (0..n).map(|c| sing.var(c)).collect();
    assert!(matches!(
        sing_factor
            .factorise(&mut sing_basic, &sing.matrix)
            .unwrap(),
        factor::Factorised::Repaired { .. }
    ));
    sing.assert_nonsingular(&mut sing_factor, &sing_basic, &mut Rng(12));
}

#[test]
fn cancelled_factorise_leaves_basic_intact_and_recovers_on_retry() {
    let n = 80_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let c_eff = if c == n - 1 { 0 } else { c };
                    let diag = if r == c_eff { 100.0 } else { 0.0 };
                    let off = if (r + c_eff) % 7 == 0 { 0.5 } else { 0.0 };
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = Problem {
        name: "cancel_sing".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 101.0,
    };
    let mut factor = problem.factor();
    let original: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    let mut basic = original.clone();
    let flag = AtomicBool::new(true);

    assert_eq!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Cancelled
    );
    assert_eq!(basic, original);

    // Clearing the flag lets factorise run cleanly and repair the singular basis.
    flag.store(false, Ordering::Relaxed);
    assert!(matches!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Repaired { .. }
    ));
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(99));
}

#[test]
fn mid_elimination_cancellation_polls_past_step_zero_and_clears_factors() {
    let n = 160_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| vec![(slot::Row::from_slot(c), 2.0)])
        .collect();
    let problem = Problem {
        name: "mid_elim".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 2.0,
    };
    let mut factor = problem.factor();
    let original: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    let mut basic = original.clone();
    let flag = AtomicBool::new(false);

    // Pre-set cancellation flag returns `Cancelled` cleanly without modifying `basic` or factors.
    flag.store(true, Ordering::Relaxed);
    assert_eq!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Cancelled
    );
    assert!(flag.load(Ordering::Relaxed));
    assert_eq!(basic, original);
    assert_eq!(factor.factors.upper.nonzeros(), 0);
    assert_eq!(factor.factors.lower.nonzeros(), 0);

    flag.store(false, Ordering::Relaxed);
    assert_eq!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Complete
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(101));
}

#[test]
fn cancelled_repair_loop_rolls_back_non_empty_replacements_and_clears_factors() {
    let n = 80_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let c_eff = if c == n - 1 { 0 } else { c };
                    let diag = if r == c_eff { 100.0 } else { 0.0 };
                    let off = if (r + c_eff) % 7 == 0 { 0.5 } else { 0.0 };
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = Problem {
        name: "rollback_sing".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 101.0,
    };
    let mut factor = problem.factor();
    let original: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    let mut basic = original.clone();
    let flag = AtomicBool::new(false);

    // Pre-set cancellation flag returns `Cancelled` cleanly without mutating `basic` or factors.
    flag.store(true, Ordering::Relaxed);
    assert_eq!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Cancelled
    );
    assert!(flag.load(Ordering::Relaxed));
    assert_eq!(basic, original);
    assert_eq!(factor.factors.upper.nonzeros(), 0);
    assert_eq!(factor.factors.lower.nonzeros(), 0);

    // Directly exercise `Factor::rollback` with non-empty replacements.
    let displaced_pos = slot::Position::from_slot(0);
    let displaced_var = *basic.get(displaced_pos).unwrap();
    let replacements = vec![(displaced_pos, displaced_var)];
    *basic.get_mut(displaced_pos).unwrap() = problem.var(n - 1);
    assert_ne!(basic, original);
    factor::Factor::rollback(&mut basic, &replacements).unwrap();
    assert_eq!(basic, original);

    flag.store(false, Ordering::Relaxed);
    assert!(matches!(
        factor
            .factorise_with_cancel(&mut basic, &problem.matrix, Some(&flag))
            .unwrap(),
        factor::Factorised::Repaired { .. }
    ));
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(103));
}

#[test]
fn dense_bump_runs_across_high_markowitz_thresholds_and_custom_config() {
    let n = 23_u32;
    let dense_cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let diag = if r == c { 40.0 } else { 0.0 };
                    let off = 1.0 + f64::from((r * 5 + c * 3) % 7) * 0.25;
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = Problem {
        name: "dense23_high_thresh".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(dense_cols),
        largest: 45.0,
    };
    let config = policy::DenseBump {
        tile_cap: 16,
        max_rows: 256,
        density: policy::DensityRatio::new(3, 4).unwrap(),
    };
    let mut factor = factor::Factor::new(
        problem.rows,
        problem.structurals,
        policy::Hypersparsity::On,
        policy::RefactorTrigger::default(),
        config,
    );
    // Escalate LU threshold past 0.25 (0.5 and 0.9) where the sparse guard applies and verify factorisation still succeeds.
    let _ = factor.raise_threshold();
    assert!(factor.threshold() > 0.25);
    let mut basic: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Complete
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(23));

    let _ = factor.raise_threshold();
    assert!(factor.threshold() > 0.5);
    assert_eq!(
        factor.factorise(&mut basic, &problem.matrix).unwrap(),
        factor::Factorised::Complete
    );
    problem.assert_nonsingular(&mut factor, &basic, &mut Rng(24));
}

#[test]
fn order_compaction_past_quarter_holes_matches_dense_and_hypersparse_solves() {
    let n = 20_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (0..n)
                .map(|r| {
                    let diag = if r == c { 30.0 } else { 0.0 };
                    let off = if (r + c) % 3 == 0 { 1.0 } else { 0.25 };
                    (slot::Row::from_slot(r), diag + off)
                })
                .collect()
        })
        .collect();
    let problem = Problem {
        name: "order_compact_20".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 35.0,
    };
    let mut rng = Rng(77);
    let mut basic: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();

    let mut dense_factor = factor::Factor::new(
        problem.rows,
        problem.structurals,
        policy::Hypersparsity::Off,
        policy::RefactorTrigger::default(),
        policy::DenseBump::default(),
    );
    let mut hyper_factor = problem.factor();
    dense_factor.factorise(&mut basic, &problem.matrix).unwrap();
    let mut hyper_basic = basic.clone();
    hyper_factor
        .factorise(&mut hyper_basic, &problem.matrix)
        .unwrap();
    assert_eq!(basic, hyper_basic);

    // Perform 14 updates (> n/4 holes, crossing both Sequence->Dense and Dense compaction).
    let mut updates = 0_u32;
    for _ in 0..40 {
        if updates >= 14 {
            break;
        }
        let entering = problem.nonbasic(&mut rng, &basic);
        let mut alpha_dense = scattered::Scattered::new(problem.rows);
        let mut alpha_hyper = scattered::Scattered::new(problem.rows);
        dense_factor
            .ftran(
                &problem.column(entering),
                &mut alpha_dense,
                route::Purpose::Entering,
            )
            .unwrap();
        hyper_factor
            .ftran(
                &problem.column(entering),
                &mut alpha_hyper,
                route::Purpose::Entering,
            )
            .unwrap();
        assert_eq!(bits(alpha_dense.values()), bits(alpha_hyper.values()));

        let Some(leaving) = Problem::leaving(&mut rng, &alpha_dense.entries().collect::<Vec<_>>())
        else {
            continue;
        };
        *basic.get_mut(leaving).unwrap() = entering;
        assert!(dense_factor.update(leaving).unwrap().is_none());
        assert!(hyper_factor.update(leaving).unwrap().is_none());
        updates += 1;

        // Verify FTRAN and BTRAN remain bit-identical on dense sweep vs hypersparse route.
        let mut rhs_row = scattered::Scattered::new(problem.rows);
        rhs_row
            .add(
                slot::Row::from_slot(updates % n),
                1.5,
                scattered::Mode::Sparse,
            )
            .unwrap();
        let mut out_d = scattered::Scattered::new(problem.rows);
        let mut out_h = scattered::Scattered::new(problem.rows);
        dense_factor
            .ftran(&rhs_row, &mut out_d, route::Purpose::Primal)
            .unwrap();
        hyper_factor
            .ftran(&rhs_row, &mut out_h, route::Purpose::Primal)
            .unwrap();
        assert_eq!(bits(out_d.values()), bits(out_h.values()));

        let mut rhs_pos = scattered::Scattered::new(problem.rows);
        rhs_pos.add(leaving, -2.0, scattered::Mode::Sparse).unwrap();
        let mut bout_d = scattered::Scattered::new(problem.rows);
        let mut bout_h = scattered::Scattered::new(problem.rows);
        dense_factor
            .btran(&rhs_pos, &mut bout_d, route::Purpose::Unit)
            .unwrap();
        hyper_factor
            .btran(&rhs_pos, &mut bout_h, route::Purpose::Unit)
            .unwrap();
        assert_eq!(bits(bout_d.values()), bits(bout_h.values()));
    }
    assert!(updates >= 10);
    problem.assert_nonsingular(&mut dense_factor, &basic, &mut Rng(88));
    problem.assert_nonsingular(&mut hyper_factor, &basic, &mut Rng(88));
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn disjoint_singleton_batch_and_dense_bump_agree_across_tile_caps() {
    let n = 28_u32;
    let prefix = 10_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            if c < prefix {
                vec![(slot::Row::from_slot(c), 4.0 + f64::from(c) * 0.25)]
            } else {
                let mut entries = Vec::new();
                if c % 2 == 0 {
                    entries.push((slot::Row::from_slot(c % prefix), 0.5));
                }
                for r in prefix..n {
                    let diag = if r == c { 32.0 } else { 0.0 };
                    let off = 1.0 / (1.0 + f64::from((r + c) % 5));
                    entries.push((slot::Row::from_slot(r), diag + off));
                }
                entries
            }
        })
        .collect();
    let problem = Problem {
        name: "singleton_dense_28".to_owned(),
        rows: n,
        structurals: n,
        matrix: sparse::Lines::from_lines(cols),
        largest: 36.0,
    };
    let mut reference = scattered::Scattered::new(n);
    let mut rhs = scattered::Scattered::new(n);
    for r in 0..n {
        rhs.add(
            slot::Row::from_slot(r),
            (f64::from(r) + 1.0) * 0.5,
            scattered::Mode::Sparse,
        )
        .unwrap();
    }

    let mut expected_bits: Option<Vec<u64>> = None;
    for tile_cap in [4_u32, 8, 16, 20, 64] {
        let config = policy::DenseBump {
            tile_cap,
            max_rows: 256,
            density: policy::DensityRatio::new(3, 4).unwrap(),
        };
        let mut factor = factor::Factor::new(
            problem.rows,
            problem.structurals,
            policy::Hypersparsity::On,
            policy::RefactorTrigger::default(),
            config,
        );
        for raises in 0..3 {
            if raises > 0 {
                let _ = factor.raise_threshold();
            }
            let mut basic: index::Vec<slot::Position, slot::Var> =
                (0..n).map(|c| problem.var(c)).collect();
            assert_eq!(
                factor.factorise(&mut basic, &problem.matrix).unwrap(),
                factor::Factorised::Complete
            );
            problem.assert_nonsingular(&mut factor, &basic, &mut Rng(100 + u64::from(tile_cap)));
            reference.clear();
            factor
                .ftran(&rhs, &mut reference, route::Purpose::Primal)
                .unwrap();
            let current = bits(reference.values());
            if let Some(prev) = &expected_bits {
                for (a, b) in prev.iter().zip(&current) {
                    let (fa, fb) = (f64::from_bits(*a), f64::from_bits(*b));
                    assert!((fa - fb).abs() <= 1e-11);
                }
            } else {
                expected_bits = Some(current);
            }
        }
    }
}

#[test]
fn forrest_tomlin_empty_leaving_row_fast_path_preserves_solves() {
    let n = 6_u32;
    let mut cols: Vec<Vec<(slot::Row, f64)>> = (0..n)
        .map(|c| {
            (c..n)
                .map(|r| {
                    let val = if r == c { 3.0 } else { 0.5 };
                    (slot::Row::from_slot(r), val)
                })
                .collect()
        })
        .collect();
    cols.push(
        (0..n)
            .map(|r| (slot::Row::from_slot(r), if r == 0 { 2.5 } else { 0.5 }))
            .collect(),
    );
    let problem = Problem {
        name: "ft_empty_row".to_owned(),
        rows: n,
        structurals: n + 1,
        matrix: sparse::Lines::from_lines(cols),
        largest: 3.0,
    };

    let mut updated_factor = problem.factor();
    let mut basic: index::Vec<slot::Position, slot::Var> = (0..n).map(|c| problem.var(c)).collect();
    assert_eq!(
        updated_factor
            .factorise(&mut basic, &problem.matrix)
            .unwrap(),
        factor::Factorised::Complete
    );

    let entering = problem.var(n);
    let mut alpha = scattered::Scattered::new(n);
    updated_factor
        .ftran(
            &problem.column(entering),
            &mut alpha,
            route::Purpose::Entering,
        )
        .unwrap();
    let leaving = alpha
        .entries()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap()
        .0;
    assert!(updated_factor.update(leaving).unwrap().is_none());
    *basic.get_mut(leaving).unwrap() = entering;

    let mut fresh_factor = problem.factor();
    let mut fresh_basic = basic.clone();
    assert_eq!(
        fresh_factor
            .factorise(&mut fresh_basic, &problem.matrix)
            .unwrap(),
        factor::Factorised::Complete
    );

    let mut rhs = scattered::Scattered::new(n);
    for r in 0..n {
        rhs.add(
            slot::Row::from_slot(r),
            f64::from(r) + 1.0,
            scattered::Mode::Sparse,
        )
        .unwrap();
    }
    let mut out_ft = scattered::Scattered::new(n);
    let mut out_fresh = scattered::Scattered::new(n);
    updated_factor
        .ftran(&rhs, &mut out_ft, route::Purpose::Primal)
        .unwrap();
    fresh_factor
        .ftran(&rhs, &mut out_fresh, route::Purpose::Primal)
        .unwrap();
    for (a, b) in out_ft.values().iter().zip(out_fresh.values()) {
        assert!((a - b).abs() <= 1e-12);
    }
}

#[test]
fn amortised_verify_cost_scales_refactor_interval_smoothly_across_ladder() {
    let lu_cost = 2_000_u64;
    let growth = 20_usize;
    let mut prev_rebuild = 0_u32;
    for verify_mult in [0_u64, 1, 4, 16, 32] {
        let verify_cost = lu_cost.saturating_mul(verify_mult);
        let mut policy = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, 4_800);
        policy.begin(4_800);
        policy.restart_with_verify(1_000, lu_cost, verify_cost);
        let mut rebuilt_at = None;
        for update in 1..=policy.limit() {
            for _ in 0..4 {
                policy.solved(1_000 + growth * (update as usize - 1));
            }
            if let Some(reason) = policy.updated(1.0, 1.0, 1_000 + growth * (update as usize)) {
                rebuilt_at = Some((update, reason));
                break;
            }
        }
        let (update, _) = rebuilt_at.expect("expected rebuild within limit");
        assert!(
            update >= prev_rebuild,
            "verify_mult={verify_mult} update={update} < prev={prev_rebuild}"
        );
        prev_rebuild = update;
    }
    assert!(prev_rebuild > policy::UPDATE_LIMIT_MIN);
}

#[test]
fn hypersparsity_route_scaling_ladder_preserves_bit_identical_ftran_and_btran() {
    for rows in [64_u32, 256, 1_024] {
        // Sparse lower-triangular-like block + dense tail so fill crosses hyper-sparse & dense regimes.
        let cols: Vec<Vec<(slot::Row, f64)>> = (0..rows)
            .map(|c| {
                let mut entries = vec![(slot::Row::from_slot(c), 8.0)];
                if c + 1 < rows {
                    entries.push((slot::Row::from_slot(c + 1), 0.25));
                }
                if c + 7 < rows && c % 16 == 0 {
                    entries.push((slot::Row::from_slot(c + 7), -0.125));
                }
                entries
            })
            .collect();
        let problem = Problem {
            name: format!("ladder_{rows}"),
            rows,
            structurals: rows,
            matrix: sparse::Lines::from_lines(cols),
            largest: 8.0,
        };
        let mut basic_on: index::Vec<slot::Position, slot::Var> =
            (0..rows).map(|c| problem.var(c)).collect();
        let mut basic_off = basic_on.clone();
        let mut f_on = factor::Factor::new(
            rows,
            rows,
            policy::Hypersparsity::On,
            policy::RefactorTrigger::default(),
            policy::DenseBump::default(),
        );
        let mut f_off = factor::Factor::new(
            rows,
            rows,
            policy::Hypersparsity::Off,
            policy::RefactorTrigger::default(),
            policy::DenseBump::default(),
        );
        assert_eq!(
            f_on.factorise(&mut basic_on, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );
        assert_eq!(
            f_off.factorise(&mut basic_off, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );

        // Exercise both sparse unit RHS and denser multi-entry RHS across BTRAN and FTRAN.
        for rhs_count in [1_u32, (rows / 32).max(1), (rows / 5).max(2)] {
            let mut rhs_pos = scattered::Scattered::new(rows);
            let mut rhs_row = scattered::Scattered::new(rows);
            for k in 0..rhs_count {
                let slot = (k.wrapping_mul(17)) % rows;
                rhs_pos
                    .add(
                        slot::Position::from_slot(slot),
                        1.0,
                        scattered::Mode::Sparse,
                    )
                    .unwrap();
                rhs_row
                    .add(slot::Row::from_slot(slot), 1.0, scattered::Mode::Sparse)
                    .unwrap();
            }
            rhs_pos.tidy();
            rhs_row.tidy();

            let mut bout_on = scattered::Scattered::new(rows);
            let mut bout_off = scattered::Scattered::new(rows);
            f_on.btran(&rhs_pos, &mut bout_on, route::Purpose::Unit)
                .unwrap();
            f_off
                .btran(&rhs_pos, &mut bout_off, route::Purpose::Unit)
                .unwrap();
            assert_eq!(bits(bout_on.values()), bits(bout_off.values()));

            let mut fout_on = scattered::Scattered::new(rows);
            let mut fout_off = scattered::Scattered::new(rows);
            f_on.ftran(&rhs_row, &mut fout_on, route::Purpose::Entering)
                .unwrap();
            f_off
                .ftran(&rhs_row, &mut fout_off, route::Purpose::Entering)
                .unwrap();
            assert_eq!(bits(fout_on.values()), bits(fout_off.values()));
        }
    }
}

#[test]
fn upper_btran_dense_drops_subtolerance_and_negative_zero_consistently() {
    let rows = 16_u32;
    let cols: Vec<Vec<(slot::Row, f64)>> = (0..rows)
        .map(|i| {
            // Giant negative diagonal on row 0 drives `value / diag` to tiny negative (< ZERO).
            let coeff = if i == 0 { -(1_i64 << 45) as f64 } else { 1.0 };
            vec![(slot::Row::from_slot(i), coeff)]
        })
        .collect();
    let problem = Problem {
        name: "upper_dense_zero_filter".to_owned(),
        rows,
        structurals: rows,
        matrix: sparse::Lines::from_lines(cols),
        largest: (1_i64 << 45) as f64,
    };

    let make = |hypersparsity: policy::Hypersparsity| {
        let mut f = factor::Factor::new(
            rows,
            rows,
            hypersparsity,
            policy::RefactorTrigger::default(),
            policy::DenseBump::default(),
        );
        let mut basic: index::Vec<slot::Position, slot::Var> =
            (0..rows).map(|c| problem.var(c)).collect();
        assert_eq!(
            f.factorise(&mut basic, &problem.matrix).unwrap(),
            factor::Factorised::Complete
        );
        f
    };

    let mut f_dense = make(policy::Hypersparsity::Off);
    let mut f_sparse = make(policy::Hypersparsity::On);
    let mut rhs = scattered::Scattered::new(rows);
    rhs.add(slot::Position::from_slot(0), 1e-2, scattered::Mode::Sparse)
        .unwrap();
    rhs.add(slot::Position::from_slot(1), 1.0, scattered::Mode::Sparse)
        .unwrap();
    rhs.tidy();

    let mut out_dense = scattered::Scattered::new(rows);
    let mut out_sparse = scattered::Scattered::new(rows);
    f_dense
        .btran(&rhs, &mut out_dense, route::Purpose::Unit)
        .unwrap();
    f_sparse
        .btran(&rhs, &mut out_sparse, route::Purpose::Unit)
        .unwrap();

    assert_eq!(out_dense.keys_slice(), &[slot::Row::from_slot(1)]);
    assert_eq!(out_dense.keys_slice(), out_sparse.keys_slice());
    assert_ne!(out_dense.tracking(), scattered::Index::Lost);
    assert_eq!(
        out_dense.value(slot::Row::from_slot(0)).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
}

#[test]
fn factor_policy_amortised_warmup_continuity() {
    let sizes = [8_u32, 25, 100, 300];

    // 1. Across synthetic basis sizes m in {8, 25, 100, 300}, amortized trigger respects the
    //    UPDATE_LIMIT_MIN floor (naturally clamped by hard_cap) with no discontinuities at
    //    m = 24 or m = 100.
    for hard_cap in [8_u32, 100_u32] {
        let mut prev_trigger: Option<u32> = None;
        for m in sizes {
            let mut pol = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, m);
            pol.begin(m);
            if hard_cap < pol.limit() {
                pol.set_limit(hard_cap);
            }
            let lu_cost = 350_u64;
            let growth = 20_usize;
            pol.restart(1_000, lu_cost);
            let mut triggered_at = None;
            for update in 1..=pol.limit() {
                for _ in 0..4 {
                    pol.solved(1_000 + growth * (update as usize - 1));
                }
                if let Some(reason) = pol.updated(1.0, 1.0, 1_000) {
                    triggered_at = Some((update, reason));
                    break;
                }
            }
            let (update, reason) = triggered_at.expect("expected trigger within limit");
            assert_eq!(update, policy::UPDATE_LIMIT_MIN.min(hard_cap));
            if hard_cap < policy::UPDATE_LIMIT_MIN {
                assert_eq!(reason, factor_policy::Reason::UpdateLimit);
            }
            if let Some(prev) = prev_trigger {
                assert_eq!(update, prev, "no discontinuity across m={m}");
            }
            prev_trigger = Some(update);
        }
    }

    // 2. Safety triggers (SmallDiagonal, FillGrowth > 2.0) never get skipped before warmup floor.
    let mut diag_pol = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, 100);
    diag_pol.begin(100);
    diag_pol.restart(1_000, 10_000);
    assert_eq!(
        diag_pol.updated(1e-12, 1.0, 1_000),
        Some(factor_policy::Reason::SmallDiagonal)
    );

    let mut fill_pol = factor_policy::Policy::new(policy::RefactorTrigger::Amortised, 100);
    fill_pol.begin(100);
    fill_pol.restart(1_000, 10_000);
    assert_eq!(
        fill_pol.updated(1.0, 1.0, 2_001),
        Some(factor_policy::Reason::FillGrowth)
    );
}

#[test]
fn ftran_entering_matches_ftran_bitwise_across_routes_and_column_kinds() {
    let problem = Problem::generated().into_iter().next().unwrap();
    let mut rng = Rng(42);
    let mut basic = problem.walk(&mut rng, problem.rows / 2);

    for density in [0.0, 0.2, 1.0] {
        let mut via_rhs = problem.factor();
        let mut via_direct = problem.factor();
        let mut basic_rhs = basic.clone();
        via_rhs.factorise(&mut basic_rhs, &problem.matrix).unwrap();
        let mut basic_direct = basic.clone();
        via_direct
            .factorise(&mut basic_direct, &problem.matrix)
            .unwrap();

        // Advance both factors with two updates so row etas (FTRAN row updates) are active too.
        for _ in 0..2 {
            let entering = problem.nonbasic(&mut rng, &basic_rhs);
            let rhs_col = problem.column(entering);
            let mut out_a = scattered::Scattered::new(problem.rows);
            let mut out_b = scattered::Scattered::new(problem.rows);
            via_rhs
                .ftran(&rhs_col, &mut out_a, route::Purpose::Entering)
                .unwrap();
            let direct_col = if entering.slot() >= problem.structurals as usize {
                factor::EnteringColumn::Logical(slot::Row::from_slot(
                    u32::try_from(entering.slot()).unwrap() - problem.structurals,
                ))
            } else {
                let (rows, vals) = problem
                    .matrix
                    .line_slices(u32::try_from(entering.slot()).unwrap())
                    .unwrap();
                factor::EnteringColumn::Structural(rows, vals)
            };
            via_direct.ftran_entering(direct_col, &mut out_b).unwrap();
            let entries: Vec<_> = out_a.entries().collect();
            if let Some(leaving) = Problem::leaving(&mut rng, &entries) {
                via_rhs.update(leaving).unwrap();
                via_direct.update(leaving).unwrap();
                *basic_rhs.get_mut(leaving).unwrap() = entering;
                *basic_direct.get_mut(leaving).unwrap() = entering;
            }
        }
        basic = basic_rhs.clone();

        let route = forced_route(density, policy::Hypersparsity::On);

        // Test both structural and logical entering columns.
        let structural_var = (0..problem.structurals)
            .map(|s| problem.var(s))
            .find(|v| !basic_rhs.iter().any(|(_, b)| b == v))
            .unwrap();
        let logical_row = (0..problem.rows)
            .find(|&r| {
                let v = problem.var(problem.structurals + r);
                !basic_rhs.iter().any(|(_, b)| b == &v)
            })
            .map(slot::Row::from_slot)
            .unwrap();

        for (rhs_col, direct_col) in [
            (problem.column(structural_var), {
                let (rows, vals) = problem
                    .matrix
                    .line_slices(u32::try_from(structural_var.slot()).unwrap())
                    .unwrap();
                factor::EnteringColumn::Structural(rows, vals)
            }),
            (
                problem.column(problem.var(problem.structurals + logical_row.slot() as u32)),
                factor::EnteringColumn::Logical(logical_row),
            ),
        ] {
            let mut out_rhs = scattered::Scattered::new(problem.rows);
            let mut out_direct = scattered::Scattered::new(problem.rows);
            via_rhs
                .ftran_with_route(&rhs_col, &mut out_rhs, route::Purpose::Entering, route)
                .unwrap();
            via_direct
                .ftran_entering_with_route(direct_col, &mut out_direct, route)
                .unwrap();

            assert_eq!(out_direct.keys_slice(), out_rhs.keys_slice());
            assert_eq!(bits(out_direct.values()), bits(out_rhs.values()));
            assert_eq!(
                via_direct.workspace.scratch.spike.len(),
                via_rhs.workspace.scratch.spike.len()
            );
            assert_eq!(
                via_direct
                    .workspace
                    .scratch
                    .spike
                    .iter()
                    .map(|&(r, v)| (r, v.to_bits()))
                    .collect::<Vec<_>>(),
                via_rhs
                    .workspace
                    .scratch
                    .spike
                    .iter()
                    .map(|&(r, v)| (r, v.to_bits()))
                    .collect::<Vec<_>>()
            );
            assert_eq!(via_direct.stats, via_rhs.stats);
            assert_eq!(via_direct.schedule, via_rhs.schedule);
        }
    }
}
