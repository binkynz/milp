//! Flow covers over capacity rows that differ only in their switch.
//!
//! Capacity rows `sum_i w_i x_ij <= C y_j` are twins when they carry the same loads of the same
//! packing rows `sum_j x_ij <= d_i` at the same costs. The relaxation moves load between twins for
//! free, so a cover over one row never moves the bound; only the number of open twins matters.
//! Loads fixed away and switches fixed on do not separate twins, and the cover holds for any rows
//! of one capacity whose loads agree and share no column.
//!
//! For twins `J` and packing rows `S`, let `D = sum_{i in S} w_i d_i`, `m = ceil(D / C)`, and
//! `r = D - (m - 1) C` with `r < C`. Then
//!
//! `sum_{i in S} sum_{j in J} w_i x_ij + r (m - sum_{j in J} y_j) <= D`
//!
//! follows from one split on the number `n = sum_{j in J} y_j` of open twins, where rows left out
//! below only drop non-negative loads:
//!
//! - `n >= m`: the packing rows of `S` weighted by `w_i`, plus `r` times `m - n <= 0`.
//! - `n <= m - 1`: the capacity rows, plus `C - r` times `n - (m - 1) <= 0`. The right-hand side
//!   is `(C - r) (m - 1) = D - r m`.
//!
//! No single rounding of a row sum gives this cut, so its certificate is that split.
//!
//! # References
//!
//! - Manfred W. Padberg, Tony J. Van Roy, Laurence A. Wolsey (1985). Valid linear inequalities
//!   for fixed charge problems. Operations Research 33(4):842-861.
//! - Karen Aardal, Yves Pochet, Laurence A. Wolsey (1995). Capacitated facility location: valid
//!   inequalities and facets. Mathematics of Operations Research 20(3):562-582.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::problem::{self, column, objective};
use milp_core::space::validity;
use milp_core::{clock, util};
use milp_model::kernel::{cut, cut_proof};

use crate::families::flow::extract::split;
use crate::{env as separate, exact};

/// Weight of a packing row on a capacity row, with the cost of serving it there.
type Load = (i128, i64);

/// Twin capacity rows of a formulation, which only its rows, costs, and root bounds determine.
#[derive(Clone, Debug, Default)]
pub(crate) struct TwinIndex {
    packing: Packing,
    groups: Vec<Twins>,
}

/// Capacity rows of one size whose loads agree wherever they share a packing row.
#[derive(Clone, Debug)]
struct Twins {
    size: i128,
    loads: BTreeMap<usize, Load>,
    rows: Vec<separate::BaseInequality>,
}

/// Demand and scope of every packing row, and the tightest one holding each column.
#[derive(Clone, Debug, Default)]
struct Packing {
    rows: Vec<PackingRow>,
    row_of: Vec<Option<usize>>,
}

/// Packing row `sum_j x_ij <= demand`, with the premises that prove it.
#[derive(Clone, Debug)]
struct PackingRow {
    demand: i128,
    premises: Vec<(cut_proof::RowPremise, i128)>,
    validity: validity::Validity,
}

/// Capacity row `loads <= C y`, or `loads <= C` once its switch is fixed on.
struct Capacity<'a> {
    base: &'a separate::BaseInequality,
    size: i128,
}

/// Served packing rows a cover takes, the twins `m` they need, and the load `r` on the last one.
#[derive(Clone, Copy, Debug)]
struct Cover {
    len: usize,
    needed: i128,
    excess: i128,
}

/// Packing row served by a twin group.
struct Served {
    row: usize,
    weight: i128,
    demand: i128,
    share: f64,
}

/// Formulation a [`TwinIndex`] is built from, with the operations spent on it so far.
pub(crate) struct TwinScan<'a> {
    problem: &'a problem::Problem,
    col_sides: &'a [exact::BoundSides],
    cancel: Option<&'a clock::CancelToken>,
    limit: u64,
    ops: u64,
}

impl<'a> TwinScan<'a> {
    pub(crate) const fn new(
        problem: &'a problem::Problem,
        col_sides: &'a [exact::BoundSides],
        limit: u64,
        cancel: Option<&'a clock::CancelToken>,
    ) -> Self {
        Self {
            problem,
            col_sides,
            cancel,
            limit,
            ops: 0,
        }
    }

    /// Groups the twins of `bases` at the costs of `level`, or returns `None` when the scan ends
    /// early. The operations spent come with either.
    pub(crate) fn run(
        mut self,
        bases: &[separate::BaseInequality],
        level: objective::LevelId,
    ) -> (Option<TwinIndex>, u64) {
        let index = self.index(bases, level);

        (index, self.ops)
    }

    fn index(
        &mut self,
        bases: &[separate::BaseInequality],
        level: objective::LevelId,
    ) -> Option<TwinIndex> {
        let mut capacity = self.switched_rows(bases, level);
        if capacity.is_empty() {
            return Some(TwinIndex::default());
        }
        let packing = self.packing_rows(bases, &mut capacity)?;
        let capacity = self.packed_rows(capacity, &packing)?;
        if capacity.is_empty() {
            return Some(TwinIndex::default());
        }
        let costs = self.costs(level)?;
        let mut groups: Vec<Twins> = Vec::new();
        for row in &capacity {
            self.charge(exact::merge_ops(row.base.derivation.len()))?;
            let Some(loads) = packing.loads_of(row.base, &costs) else {
                continue;
            };
            let mut home = None;
            for (idx, twins) in groups.iter().enumerate() {
                if twins.size != row.size {
                    continue;
                }
                let (agrees, read) = twins.agrees_with(&loads);
                self.charge(exact::sweep_ops(read))?;
                if agrees {
                    home = Some(idx);
                    break;
                }
            }
            if let Some(twins) = home.and_then(|idx| groups.get_mut(idx)) {
                twins.loads.extend(loads);
                twins.rows.push(row.base.clone());
            } else {
                groups.push(Twins {
                    size: row.size,
                    loads,
                    rows: vec![row.base.clone()],
                });
            }
        }
        groups.retain(|twins| twins.rows.len() >= 2);

        Some(TwinIndex { packing, groups })
    }

    /// Adds `ops`, or returns `None` once the scan has to stop.
    fn charge(&mut self, ops: u64) -> Option<()> {
        self.ops = self.ops.saturating_add(ops);

        (self.ops < self.limit && !clock::CancelToken::any_cancelled(self.cancel)).then_some(())
    }

    /// Capacity rows with a free switch that can overload, less those whose size no other one has.
    ///
    /// Runs once per collection of `bases`, which has already paid for reading their terms, so a
    /// formulation without twins is not charged.
    fn switched_rows<'b>(
        &self,
        bases: &'b [separate::BaseInequality],
        level: objective::LevelId,
    ) -> Vec<Capacity<'b>> {
        let objectives = self.problem.objectives();
        let Some(costs) = objectives
            .level(level)
            .and_then(|level| objectives.objective(level.objective()))
        else {
            return Vec::new();
        };
        let mut found: Vec<_> = bases
            .iter()
            .filter(|base| base.derivation.upper() == 0 && base.derivation.len() >= 3)
            .filter_map(|base| {
                let (switch, size) = switch_of(base)?;
                let is_free = costs
                    .terms()
                    .binary_search_by_key(&switch, |&(col, _)| col)
                    .is_err();

                (is_free
                    && separate::is_binary_column(self.problem, self.col_sides, switch)
                    && self.can_overload(base, size))
                .then_some(Capacity { base, size })
            })
            .collect();
        drop_single_sizes(&mut found);

        found
    }

    /// Rows of `capacity` whose every load is in a packing row, less those whose size no other one
    /// has.
    fn packed_rows<'b>(
        &mut self,
        capacity: Vec<Capacity<'b>>,
        packing: &Packing,
    ) -> Option<Vec<Capacity<'b>>> {
        let mut found = Vec::new();
        for row in capacity {
            let is_packed = self.all_terms(row.base, |(col, coeff)| {
                coeff < 0 || packing.row_of(col).is_some()
            })?;
            if is_packed {
                found.push(row);
            }
        }
        drop_single_sizes(&mut found);

        Some(found)
    }

    /// Whether every term of `base` passes `test`, charged for the terms read to tell.
    fn all_terms(
        &mut self,
        base: &separate::BaseInequality,
        test: impl Fn((column::Id, i128)) -> bool,
    ) -> Option<bool> {
        let passed = base
            .derivation
            .terms()
            .take_while(|&term| test(term))
            .count();
        self.charge(exact::sweep_ops(passed.saturating_add(1)))?;

        Some(passed == base.derivation.len())
    }

    /// Whether the loads of a row can exceed its capacity. A row that one open switch serves in
    /// full has nothing to cover.
    fn can_overload(&self, base: &separate::BaseInequality, size: i128) -> bool {
        let mut total = 0_i128;
        base.derivation
            .terms()
            .filter(|&(_, coeff)| coeff > 0)
            .any(|(col, coeff)| {
                let upper = self
                    .col_sides
                    .get(col.slot())
                    .and_then(exact::BoundSides::exact_upper);
                let load = upper.and_then(|hi| coeff.checked_mul(i128::from(hi)));
                match load.and_then(|load| total.checked_add(load)) {
                    Some(sum) => {
                        total = sum;
                        total > size
                    }
                    None => true,
                }
            })
    }

    /// Indexes the packing rows and appends to `capacity` the rows whose switch is fixed on.
    fn packing_rows<'b>(
        &mut self,
        bases: &'b [separate::BaseInequality],
        capacity: &mut Vec<Capacity<'b>>,
    ) -> Option<Packing> {
        let columns = self.problem.columns().len();
        self.charge(util::sat_u64(columns.div_ceil(8)))?;
        let col_sides = self.col_sides;
        let sizes: BTreeSet<i128> = capacity.iter().map(|row| row.size).collect();
        let mut packing = Packing {
            rows: Vec::new(),
            row_of: vec![None; columns],
        };
        for base in bases {
            let size = base.derivation.upper();
            if size <= 0 {
                continue;
            }
            if sizes.contains(&size) && self.all_terms(base, |(_, coeff)| coeff > 0)? {
                capacity.push(Capacity { base, size });
            } else if self.all_terms(base, |term| is_unit(col_sides, term))? {
                packing.push(base);
            }
        }

        Some(packing)
    }

    fn costs(&mut self, level: objective::LevelId) -> Option<Vec<i64>> {
        let columns = self.problem.columns().len();
        self.charge(util::sat_u64(columns.div_ceil(4)))?;
        let mut costs = vec![0; columns];
        let objectives = self.problem.objectives();
        let level = objectives.level(level)?;
        for &(col, coeff) in objectives.objective(level.objective())?.terms() {
            if let Some(slot) = costs.get_mut(col.slot()) {
                *slot = coeff;
            }
        }

        Some(costs)
    }
}

impl Packing {
    fn push(&mut self, base: &separate::BaseInequality) {
        let demand = base.derivation.upper();
        for (col, _) in base.derivation.terms() {
            let held = self.row_of(col).and_then(|row| self.rows.get(row));
            if held.is_none_or(|other| demand < other.demand)
                && let Some(slot) = self.row_of.get_mut(col.slot())
            {
                *slot = Some(self.rows.len());
            }
        }
        self.rows.push(PackingRow {
            demand,
            premises: base.rows.clone(),
            validity: base.validity,
        });
    }

    fn row_of(&self, col: column::Id) -> Option<usize> {
        self.row_of.get(col.slot()).copied().flatten()
    }

    /// Loads of a capacity row, or `None` when one has no packing row or two loads of one packing
    /// row differ.
    fn loads_of(
        &self,
        base: &separate::BaseInequality,
        costs: &[i64],
    ) -> Option<BTreeMap<usize, Load>> {
        let mut loads = BTreeMap::new();
        for (col, coeff) in base.derivation.terms() {
            if coeff > 0 {
                let load = (coeff, costs.get(col.slot()).copied()?);
                let held = loads.insert(self.row_of(col)?, load);
                if held.is_some_and(|held| held != load) {
                    return None;
                }
            }
        }

        Some(loads)
    }
}

impl Twins {
    /// Whether no shared load differs and at least half of `loads` are shared, with the number of
    /// loads read to tell.
    fn agrees_with(&self, loads: &BTreeMap<usize, Load>) -> (bool, usize) {
        let mut shared = 0_usize;
        let mut read = 0_usize;
        let agrees = loads.iter().all(|(row, load)| {
            read = read.saturating_add(1);
            self.loads.get(row).is_none_or(|held| {
                shared = shared.saturating_add(1);
                held == load
            })
        });

        (agrees && shared.saturating_mul(2) >= loads.len(), read)
    }
}

impl TwinIndex {
    #[cfg(test)]
    pub(crate) fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// Separates the most violated cover of every twin group.
    pub(super) fn separate(
        &self,
        env: &separate::SeparationEnv<'_>,
        work: &mut u64,
    ) -> Vec<cut::Cut> {
        let mut cuts = Vec::new();
        for twins in &self.groups {
            if *work >= env.control.budget || env.is_cancelled() {
                break;
            }
            cuts.extend(self.cover(env, twins, work));
        }

        cuts
    }

    fn cover(
        &self,
        env: &separate::SeparationEnv<'_>,
        twins: &Twins,
        work: &mut u64,
    ) -> Option<cut::Cut> {
        let (ranked, open) = self.rank_served(env, twins, work);
        let cover = best_cover(&ranked, twins.size, open)?;
        let served = ranked.get(..cover.len)?;
        let (deriv, scope) = self.assemble(env, twins, served, cover)?;
        *work = work.saturating_add(exact::merge_ops(deriv.len()));
        let min_efficacy = env.control.settings.flow.min_efficacy.approximate();
        if env.is_certified_vipr() {
            let split = self.split(twins, served, cover)?;

            return split
                .into_cut(env, cut::SeparatorSlot::Flow, scope, &deriv, work)
                .filter(|found| env.relaxation.is_separated_by(found, min_efficacy));
        }

        separate::finalize_separated(
            &deriv,
            cut::SeparatorSlot::Flow,
            env,
            cut_proof::CutProof::uncertified(env.scope.guard(scope)),
            min_efficacy,
        )
    }

    /// Adds up the cut `sum w_i x_ij - r sum y_j <= D - r m`, with the scope it holds in.
    ///
    /// Returns `None` when two rows share a column: the packing rows bound each load once, so the
    /// cover holds only over rows with loads of their own.
    fn assemble(
        &self,
        env: &separate::SeparationEnv<'_>,
        twins: &Twins,
        served: &[Served],
        cover: Cover,
    ) -> Option<(exact::Derivation, validity::Validity)> {
        let mut covered = BTreeSet::new();
        let mut upper = cover.excess.checked_mul(cover.needed)?.checked_neg()?;
        let mut scope = env.scope.validity;
        for item in served {
            covered.insert(item.row);
            upper = upper.checked_add(item.weight.checked_mul(item.demand)?)?;
            let validity = self.packing.rows.get(item.row)?.validity;
            scope = separate::join_validity(scope, validity, env.scope.lineage)?;
        }
        let mut terms = Vec::new();
        for base in &twins.rows {
            scope = separate::join_validity(scope, base.validity, env.scope.lineage)?;
            if base.derivation.upper() > 0 {
                upper = upper.checked_add(cover.excess)?;
            }
            for (col, coeff) in base.derivation.terms() {
                if coeff < 0 {
                    terms.push((col, cover.excess.checked_neg()?));
                } else if self
                    .packing
                    .row_of(col)
                    .is_some_and(|row| covered.contains(&row))
                {
                    terms.push((col, coeff));
                }
            }
        }

        let count = terms.len();
        let deriv = exact::Derivation::raw_exact(terms, upper)?;

        (deriv.len() == count).then_some((deriv, scope))
    }

    /// The split on the number of open twins that proves a cover.
    fn split(&self, twins: &Twins, served: &[Served], cover: Cover) -> Option<split::Split> {
        let mut terms = Vec::new();
        let mut floor = cover.needed.checked_sub(1)?;
        let mut capacity = Vec::new();
        for base in &twins.rows {
            capacity.extend_from_slice(&base.rows);
            let switch = base.derivation.terms().find(|&(_, coeff)| coeff < 0);
            match switch {
                Some((col, _)) => terms.push((col, 1)),
                None => floor = floor.checked_sub(1)?,
            }
        }
        let mut packing = Vec::with_capacity(served.len());
        for item in served {
            for &(premise, weight) in &self.packing.rows.get(item.row)?.premises {
                packing.push((premise, weight.checked_mul(item.weight)?));
            }
        }

        Some(split::Split {
            terms,
            floor,
            arms: [capacity, packing],
            weights: [twins.size.checked_sub(cover.excess)?, cover.excess],
        })
    }

    /// Packing rows by the share of their demand the twins serve, with the number of open twins.
    fn rank_served(
        &self,
        env: &separate::SeparationEnv<'_>,
        twins: &Twins,
        work: &mut u64,
    ) -> (Vec<Served>, f64) {
        let mut flow: BTreeMap<usize, f64> = BTreeMap::new();
        let mut open = 0.0_f64;
        for base in &twins.rows {
            *work = work.saturating_add(exact::sweep_ops(base.derivation.len()));
            if base.derivation.upper() > 0 {
                open += 1.0;
            }
            for (col, coeff) in base.derivation.terms() {
                let value = env.relaxation.value(col);
                if coeff < 0 {
                    open += value;
                } else if value > 0.0
                    && let Some(row) = self.packing.row_of(col)
                {
                    *flow.entry(row).or_insert(0.0) += value;
                }
            }
        }
        let mut ranked: Vec<Served> = twins
            .loads
            .iter()
            .filter_map(|(&row, &(weight, _))| {
                let demand = self.packing.rows.get(row)?.demand;
                let share = flow.get(&row)? / (demand as f64);
                share.is_finite().then_some(Served {
                    row,
                    weight,
                    demand,
                    share,
                })
            })
            .collect();
        *work = work.saturating_add(exact::merge_ops(ranked.len()));
        ranked.sort_by(|l, r| r.share.total_cmp(&l.share).then_with(|| l.row.cmp(&r.row)));

        (ranked, open)
    }
}

/// Whether a term is a unit coefficient on a non-negative column.
fn is_unit(col_sides: &[exact::BoundSides], (col, coeff): (column::Id, i128)) -> bool {
    coeff == 1
        && col_sides
            .get(col.slot())
            .and_then(exact::BoundSides::exact_lower)
            .is_some_and(|lo| lo >= 0)
}

/// Drops the rows whose size no other one has.
fn drop_single_sizes(rows: &mut Vec<Capacity<'_>>) {
    let mut sizes = BTreeMap::new();
    for row in &*rows {
        *sizes.entry(row.size).or_insert(0_usize) += 1;
    }
    rows.retain(|row| sizes.get(&row.size).is_some_and(|&count| count >= 2));
}

/// Switch `y` and capacity `C` of a row `loads <= C y` with `C >= 2`.
fn switch_of(base: &separate::BaseInequality) -> Option<(column::Id, i128)> {
    let mut negative = base.derivation.terms().filter(|&(_, coeff)| coeff < 0);
    let (switch, coeff) = negative.next()?;

    (coeff < -1 && negative.next().is_none())
        .then(|| coeff.checked_neg())
        .flatten()
        .map(|size| (switch, size))
}

/// Prefix of `ranked` whose cover is violated most relative to its norm.
fn best_cover(ranked: &[Served], cap: i128, open: f64) -> Option<Cover> {
    let (mut total, mut served, mut norm) = (0_i128, 0.0_f64, 0.0_f64);
    let mut best: Option<(f64, Cover)> = None;
    for (idx, item) in ranked.iter().enumerate() {
        let load = item.weight.checked_mul(item.demand)?;
        total = total.checked_add(load)?;
        served += (load as f64) * item.share;
        norm += (item.weight as f64) * (item.weight as f64);
        let excess = total.checked_rem(cap)?;
        if excess == 0 {
            continue;
        }
        let needed = total.checked_div(cap)?.checked_add(1)?;
        let step = excess as f64;
        let violation = served + step * ((needed as f64) - open) - (total as f64);
        let score = violation / (norm + step * step).sqrt();
        if violation > 0.0 && best.is_none_or(|(prev, _)| score > prev) {
            let cover = Cover {
                len: idx.saturating_add(1),
                needed,
                excess,
            };
            best = Some((score, cover));
        }
    }

    best.map(|(_, cover)| cover)
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{Problem, builder, column, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::{cut, model, structure};
    use milp_model::policy;
    use milp_testkit::prng;

    use crate::env as separate;
    use crate::exact;
    use crate::families::flow::extract::split;

    const TWINS: usize = 3;
    const LOADS: usize = 4;

    /// Three capacity rows of size 5 over four customers served at most once. Columns are
    /// `x[customer][twin]`, then `y[twin]`.
    fn facilities(weights: [[i64; LOADS]; TWINS], costs: [i64; TWINS]) -> Problem {
        let mut b = builder::Builder::new();
        let mut tags = (0..).map(|i| constraint::Origin::Model(constraint::Tag::new(i)));
        let mut rows = vec![Vec::new(); TWINS];
        for _ in 0..LOADS {
            let mut served = Vec::new();
            for row in &mut rows {
                let x = b.add_binary().expect("x");
                served.push((x, 1));
                row.push(x);
            }
            let tag = tags.next().expect("tag");
            b.add_linear_domain(served, domain::Range::AtMost(1), tag)
                .expect("packing");
        }
        let mut objective = Vec::new();
        for ((row, weights), cost) in rows.into_iter().zip(weights).zip(costs) {
            objective.extend(row.iter().map(|&x| (x, -cost)));
            let mut terms: Vec<_> = row.into_iter().zip(weights).collect();
            terms.push((b.add_binary().expect("y"), -5));
            let tag = tags.next().expect("tag");
            b.add_linear_domain(terms, domain::Range::AtMost(0), tag)
                .expect("capacity");
        }
        b.add_level(
            objective::Sense::Minimize,
            objective,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");

        b.build().expect("prob")
    }

    fn scan(prob: &Problem, budget: u64) -> (Option<super::TwinIndex>, u64) {
        let col_sides = exact::read_col_bound_sides(prob);
        let row_sides = exact::read_row_bound_sides(prob);
        let bases = separate::collect_base_inequalities(prob, &row_sides, prob.validity());

        super::TwinScan::new(prob, &col_sides, budget, None).run(&bases, objective::LevelId::new(0))
    }

    fn separate(prob: &Problem, point: &[f64], budget: u64) -> Vec<cut::Cut> {
        separate_in(prob, point, budget, policy::CertifiedMode::Off)
    }

    fn separate_in(
        prob: &Problem,
        point: &[f64],
        budget: u64,
        certified: policy::CertifiedMode,
    ) -> Vec<cut::Cut> {
        let km = model::Model::from_problem(prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides = exact::read_col_bound_sides(prob);
        let row_sides = exact::read_row_bound_sides(prob);
        let level = objective::LevelId::new(0);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, point),
            separate::SeparationScope::root(prob.validity(), level),
        )
        .with_certified(certified);
        let (index, _) = scan(prob, budget);

        index.map_or_else(Vec::new, |index| index.separate(&env, &mut 0))
    }

    fn spread(open: f64) -> Vec<f64> {
        let mut point = vec![1.0 / 3.0; LOADS * TWINS];
        point.extend([open; TWINS]);
        point
    }

    #[test]
    fn twin_cover_keeps_every_feasible_point() {
        let weights = [2, 3, 3, 3];
        let prob = facilities([weights; TWINS], [7; TWINS]);
        // The point serves everyone from 2.2 twins of the 3 the loads need.
        let cuts = separate(&prob, &spread(11.0 / 15.0), 10_000);
        assert_eq!(cuts.len(), 1);

        let columns = LOADS * TWINS + TWINS;
        for mask in 0_u32..1 << columns {
            let on = |slot: usize| i64::from(mask >> slot & 1);
            let is_packed =
                (0..LOADS).all(|i| (0..TWINS).map(|j| on(i * TWINS + j)).sum::<i64>() <= 1);
            let fits = (0..TWINS).all(|j| {
                let loads = weights.iter().enumerate();
                let load: i64 = loads.map(|(i, weight)| weight * on(i * TWINS + j)).sum();
                load <= 5 * on(LOADS * TWINS + j)
            });
            if is_packed && fits {
                for cut in &cuts {
                    let lhs: i64 = cut.terms().iter().map(|&(c, a)| a * on(c.slot())).sum();
                    assert!(lhs <= cut.upper(), "{mask:b}");
                }
            }
        }
    }

    #[test]
    fn a_split_on_the_open_twins_certifies_the_cover() {
        let prob = facilities([[2, 3, 3, 3]; TWINS], [7; TWINS]);
        let point = spread(11.0 / 15.0);
        let certified = separate_in(&prob, &point, 10_000, policy::CertifiedMode::Vipr);

        assert_eq!(certified.len(), 1);
        for cut in &certified {
            split::tests::assert_split_proves(&prob, cut);
        }
        let unchecked = separate(&prob, &point, 10_000);
        let rows = |cuts: &[cut::Cut]| -> Vec<_> {
            cuts.iter()
                .map(|c| (c.terms().to_vec(), c.upper()))
                .collect()
        };
        assert_eq!(rows(&certified), rows(&unchecked));
    }

    #[test]
    fn rows_that_differ_in_a_load_or_a_cost_are_not_twins() {
        let point = spread(11.0 / 15.0);
        let alike = [2, 3, 3, 3];
        let loads = [alike, [3, 2, 3, 3], [3, 3, 2, 3]];
        assert!(separate(&facilities(loads, [7; TWINS]), &point, 10_000).is_empty());
        assert!(separate(&facilities([alike; TWINS], [5, 6, 7]), &point, 10_000).is_empty());
    }

    /// Checks every cut at `point` against each 0-1 point of `prob` and against its certificate, and
    /// returns how many there are.
    fn check(prob: &Problem, point: &[f64]) -> usize {
        let rows: Vec<_> = prob
            .constraints()
            .iter()
            .map(|(_, c)| c.as_linear().expect("linear"))
            .collect();
        let cuts = separate(prob, point, 100_000);
        let certified = separate_in(prob, point, 100_000, policy::CertifiedMode::Vipr);
        for mask in 0_u32..1 << prob.columns().len() {
            let sum = |terms: &[(column::Id, i64)]| -> i64 {
                let on = terms.iter().filter(|(c, _)| mask >> c.slot() & 1 == 1);
                on.map(|&(_, a)| a).sum()
            };
            let is_feasible = rows.iter().all(|row| {
                row.range()
                    .bounds()
                    .1
                    .is_none_or(|hi| sum(row.terms()) <= hi)
            });
            for cut in cuts.iter().filter(|_| is_feasible) {
                assert!(sum(cut.terms()) <= cut.upper(), "{mask:b} {cut:?}");
            }
        }
        for cut in &certified {
            split::tests::assert_split_proves(prob, cut);
        }
        let rows = |cuts: &[cut::Cut]| -> Vec<_> {
            cuts.iter()
                .map(|c| (c.terms().to_vec(), c.upper()))
                .collect()
        };
        assert_eq!(rows(&certified), rows(&cuts));

        cuts.len()
    }

    /// Model over binaries with rows `terms <= upper` and unit costs on the listed columns.
    fn binaries(columns: usize, rows: Vec<(Vec<(usize, i64)>, i64)>, costs: &[usize]) -> Problem {
        let mut b = builder::Builder::new();
        for _ in 0..columns {
            b.add_binary().expect("x");
        }
        let id = |slot: usize| column::Id::new(u32::try_from(slot).expect("slot"));
        for (tag, (terms, upper)) in (0..).zip(rows) {
            let terms: Vec<_> = terms.into_iter().map(|(slot, a)| (id(slot), a)).collect();
            let tag = constraint::Origin::Model(constraint::Tag::new(tag));
            b.add_linear_domain(terms, domain::Range::AtMost(upper), tag)
                .expect("row");
        }
        b.add_level(
            objective::Sense::Minimize,
            costs.iter().map(|&slot| (id(slot), -1)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");

        b.build().expect("prob")
    }

    #[test]
    fn rows_over_the_same_loads_are_not_twins() {
        // `3a + 3b <= 5 y` three times over: `a` alone opens every switch, so a cover that counts
        // it once per row would cut it off.
        let mut rows = vec![(vec![(0, 1), (5, 1)], 1), (vec![(1, 1), (5, 1)], 1)];
        for switch in 2..5 {
            rows.push((vec![(0, 3), (1, 3), (switch, -5)], 0));
        }
        let prob = binaries(6, rows, &[0, 1]);

        check(&prob, &[0.8, 0.8, 0.96, 0.96, 0.96, 0.0]);
        check(&prob, &[0.5, 0.5, 0.6, 0.6, 0.6, 0.0]);
    }

    /// Up to four capacity rows over up to three customers. Rows may share a customer's column,
    /// lose a load, or have their switch fixed on.
    fn random_twins(rng: &mut prng::SplitMix64) -> (Problem, Vec<f64>) {
        let twins = rng.range_usize(2, 4);
        let customers = rng.range_usize(2, 3);
        let size = rng.range_usize(2, 5) as i64;
        let (mut rows, mut point) = (Vec::new(), Vec::new());
        let mut capacity = vec![(Vec::new(), 0.0_f64); twins];
        for _ in 0..customers {
            let weight = rng.range_usize(2, 6) as i64;
            let is_shared = rng.range_usize(0, 7) == 0;
            let first = point.len();
            let columns = first..first + if is_shared { 1 } else { twins };
            let demand = rng.range_usize(1, 2).min(columns.len());
            let share = (demand * rng.range_usize(8, 10)) as f64 / (10 * columns.len()) as f64;
            for (twin, (loads, load)) in capacity.iter_mut().enumerate() {
                if rng.range_usize(0, 9) > 0 {
                    loads.push((if is_shared { first } else { first + twin }, weight));
                    *load += weight as f64 * share;
                }
            }
            point.resize(columns.end, share);
            rows.push((columns.map(|slot| (slot, 1)).collect(), demand as i64));
        }
        let costs: Vec<_> = (0..point.len()).collect();
        for (mut loads, load) in capacity {
            if rng.range_usize(0, 7) == 0 {
                rows.push((loads, size));
                continue;
            }
            loads.push((point.len(), -size));
            point.push((load / size as f64).min(1.0));
            rows.push((loads, 0));
        }

        (binaries(point.len(), rows, &costs), point)
    }

    #[test]
    fn random_covers_are_certified_and_keep_every_feasible_point() {
        let mut rng = prng::SplitMix64::new(98);
        let found: usize = (0..3_000)
            .map(|_| {
                let (prob, point) = random_twins(&mut rng);
                check(&prob, &point)
            })
            .sum();

        assert!(found >= 200, "{found}");
    }

    #[test]
    fn a_scan_without_twins_is_free() {
        // One switched row, and two whose capacities differ.
        for sizes in [vec![5], vec![5, 7]] {
            let mut rows = vec![(vec![(0, 1), (1, 1)], 1)];
            for (idx, size) in sizes.into_iter().enumerate() {
                rows.push((vec![(0, 2), (1, 3), (2 + idx, -size)], 0));
            }
            let prob = binaries(4, rows, &[0, 1]);
            let (index, ops) = scan(&prob, 10_000);
            assert!(index.is_some_and(|index| index.groups.is_empty()));
            assert_eq!(ops, 0);
        }
    }

    #[test]
    fn a_row_one_switch_serves_in_full_is_no_twin() {
        // Both rows carry `2 + 3` at most, which is exactly their capacity.
        let mut rows = vec![(vec![(0, 1), (2, 1)], 1), (vec![(1, 1), (3, 1)], 1)];
        rows.push((vec![(0, 2), (1, 3), (4, -5)], 0));
        rows.push((vec![(2, 2), (3, 3), (5, -5)], 0));
        let prob = binaries(6, rows, &[0, 1, 2, 3]);
        let (index, ops) = scan(&prob, 10_000);

        assert!(index.is_some_and(|index| index.groups.is_empty()));
        assert_eq!(ops, 0);
    }

    #[test]
    fn a_scan_out_of_budget_returns_no_index() {
        let prob = facilities([[2, 3, 3, 3]; TWINS], [7; TWINS]);
        assert!(separate(&prob, &spread(11.0 / 15.0), 4).is_empty());
    }
}
