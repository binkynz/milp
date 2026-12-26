//! LP-guided multi-row continuous variable elimination and 3-row complementarity MIR
//! aggregation.
//!
//! # References
//!
//! - Hugues Marchand, Laurence A. Wolsey (2001). Aggregation and mixed integer rounding to solve
//!   MIPs. Operations Research 49(3):363-371.
//! - Kati Wolter (2006). Implementation of Cutting Plane Separators for Mixed Integer Programs.
//!   Diplomarbeit, Technische Universität Berlin.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use milp_core::problem::column;
use milp_core::util;
use milp_exact::integer;

use crate::{env as separate, exact, families::mir};

// Mathematical aggregation chain depth (up to 2 partner elimination steps).

pub(crate) mod chain;
mod cutset;
mod seed;
mod surrogate;
mod telescope;
mod triplet;

pub(super) const AGGR_CHAIN_DEPTH: usize = 2;
const MAX_TRIPLET_WEIGHT: i128 = 1_000_000_000;
const MIN_TRIPLET_MULT: f64 = 1e-6;
const MAX_TRIPLET_MULT: f64 = 1e6;
pub(super) const TIGHT_SLACK: f64 = 1e-4;
pub(super) const BOUND_DIST_EPS: f64 = 0.05;
pub(super) const BOUND_VIOL_TOL: f64 = 1e-5;
pub(super) const CONSERVATION_SLACK_CAP: f64 = 1.0 - 1e-6;
pub(super) const MAX_CONSERVATION_DYNAMISM: u128 = 1_000_000;
pub(super) const MAX_CHAIN_COEFF: i128 = 1_000_000_000_000;
pub(super) const MAX_STEP_MULT: i128 = 1_000_000;
const AGGR_SCORE_SCALES: [i128; 3] = [1, 2, 4];

#[derive(Clone, Copy)]
pub(super) struct Partner {
    pub(super) base_idx: usize,
    pub(super) coeff: i128,
    pub(super) slack: f64,
    pub(super) bad_cont: usize,
    pub(super) cont_count: usize,
    pub(super) len: usize,
}

#[derive(Default)]
pub(super) struct PartnerBuckets {
    pos: Vec<Partner>,
    neg: Vec<Partner>,
}

impl PartnerBuckets {
    /// Partners whose coefficient can cancel a term of coefficient `coeff`.
    pub(super) fn opposing(&self, coeff: i128) -> &[Partner] {
        if coeff >= 0 { &self.neg } else { &self.pos }
    }
}

/// Row with badly bounded continuous columns that aggregation may cancel.
pub(super) struct SeedRow {
    unbounded: bool,
    slack: f64,
    bad_cont: usize,
    len: usize,
    pub(super) base_idx: usize,
}

/// Aggregated row with its best steering efficacy and count of badly bounded columns.
pub(super) struct ScoredBase {
    pub(super) eff_sq: f64,
    pub(super) bad_cont: usize,
    pub(super) base: separate::BaseInequality,
}

impl ScoredBase {
    /// Orders better candidates first: efficacy, then badly bounded columns, then support.
    pub(super) fn cmp_rank(&self, other: &Self) -> Ordering {
        other
            .eff_sq
            .total_cmp(&self.eff_sq)
            .then_with(|| self.bad_cont.cmp(&other.bad_cont))
            .then_with(|| self.base.derivation.len().cmp(&other.base.derivation.len()))
    }
}

/// Deadline that leaves each of `remaining` items an equal share of the work up to `deadline`.
fn fair_deadline(work: u64, deadline: u64, remaining: usize) -> u64 {
    let share = deadline
        .saturating_sub(work)
        .div_ceil(util::sat_u64(remaining).max(1));

    work.saturating_add(share).min(deadline)
}

/// Smallest positive multipliers of two rows whose terms `a` and `b` of opposite sign cancel.
fn cancelling_multipliers(a: i128, b: i128) -> Option<(i128, i128)> {
    let gcd = i128::try_from(integer::gcd_u128(a.unsigned_abs(), b.unsigned_abs())).ok()?;
    if gcd <= 0 {
        return None;
    }
    let mult_a = b.checked_abs()? / gcd;
    let mult_b = a.checked_abs()? / gcd;

    (mult_a > 0 && mult_b > 0).then_some((mult_a, mult_b))
}

/// Indexes the tight rows by continuous column and ranks the rows worth aggregating.
fn index_rows(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    work: &mut u64,
) -> (BTreeMap<column::Id, PartnerBuckets>, Vec<SeedRow>) {
    let mut index: BTreeMap<column::Id, PartnerBuckets> = BTreeMap::new();
    let mut seeds: Vec<SeedRow> = Vec::new();
    let mut conts: Vec<(column::Id, i128)> = Vec::new();
    for (base_idx, base) in bases.iter().enumerate() {
        if *work >= env.control.budget {
            break;
        }
        let len = base.derivation.len();
        *work = work.saturating_add(util::sat_u64(len.div_ceil(4)));
        let mut activity = 0.0_f64;
        let mut bad_cont = 0_usize;
        let mut unbounded = false;
        conts.clear();
        for (col, coeff) in base.derivation.terms() {
            let val = env.relaxation.value(col);
            activity += (coeff as f64) * val;
            if !separate::is_continuous_column(env.model.problem, col) {
                continue;
            }
            conts.push((col, coeff));
            if let Some((is_unbounded, _)) = seed::continuous_penalty(env, col, coeff, val) {
                bad_cont = bad_cont.saturating_add(1);
                unbounded |= is_unbounded;
            }
        }
        let slack = ((base.derivation.upper() as f64) - activity).max(0.0);
        if !slack.is_finite() {
            continue;
        }
        if bad_cont > 0 {
            seeds.push(SeedRow {
                unbounded,
                slack,
                bad_cont,
                len,
                base_idx,
            });
        }
        if slack >= TIGHT_SLACK {
            continue;
        }
        for &(col, coeff) in &conts {
            let partner = Partner {
                base_idx,
                coeff,
                slack,
                bad_cont,
                cont_count: conts.len(),
                len,
            };
            let bucket = index.entry(col).or_default();
            if coeff >= 0 {
                bucket.pos.push(partner);
            } else {
                bucket.neg.push(partner);
            }
        }
    }

    for bucket in index.values_mut() {
        for partners in [&mut bucket.pos, &mut bucket.neg] {
            partners.sort_by(|l, r| {
                l.bad_cont
                    .cmp(&r.bad_cont)
                    .then_with(|| l.slack.total_cmp(&r.slack))
                    .then_with(|| l.cont_count.cmp(&r.cont_count))
                    .then_with(|| l.len.cmp(&r.len))
                    .then_with(|| l.base_idx.cmp(&r.base_idx))
            });
        }
    }
    seeds.sort_by(|l, r| {
        r.unbounded
            .cmp(&l.unbounded)
            .then_with(|| l.slack.total_cmp(&r.slack))
            .then_with(|| l.bad_cont.cmp(&r.bad_cont))
            .then_with(|| l.len.cmp(&r.len))
            .then_with(|| l.base_idx.cmp(&r.base_idx))
    });

    (index, seeds)
}

pub(super) fn collect_aggregated_bases(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    work: &mut u64,
) -> Vec<separate::BaseInequality> {
    let (index, seeds) = index_rows(env, bases, work);
    let rem_after_scan = env.control.budget.saturating_sub(*work);
    let deadline = (*work).saturating_add(rem_after_scan.saturating_mul(2).div_ceil(3));
    let mut aggregated = Vec::new();
    for (pos, row) in seeds.iter().enumerate() {
        if *work >= deadline || env.is_cancelled() {
            break;
        }
        let Some(base) = bases.get(row.base_idx) else {
            continue;
        };
        let seed_deadline = fair_deadline(*work, deadline, seeds.len().saturating_sub(pos));
        aggregated.extend(seed::aggregate_seed(
            env,
            base,
            bases,
            &index,
            work,
            seed_deadline,
        ));
    }

    if !env.must_stop(*work) {
        aggregated.extend(triplet::collect_triplet_bases(
            env, bases, &index, &seeds, work,
        ));
    }

    aggregated
}

pub(super) fn score_candidate(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    base: separate::BaseInequality,
    work: &mut u64,
    budget: u64,
) -> ScoredBase {
    let bad_cont = base
        .derivation
        .terms()
        .filter(|&(col, coeff)| {
            separate::is_continuous_column(env.model.problem, col)
                && seed::continuous_penalty(env, col, coeff, env.relaxation.value(col)).is_some()
        })
        .count();
    let score_budget = (*work)
        .saturating_add(util::sat_u64(
            base.derivation.len().saturating_mul(6).max(24),
        ))
        .min(budget);
    let eff_sq = mir::transform::MirTransformed::from_base_with_mode(
        env,
        bases,
        &base,
        mir::transform::PremiseMode::SteeringOnly,
    )
    .and_then(|transformed| {
        let steering =
            mir::steering::MirSteering::from_transformed(&transformed, env.relaxation.point)?;
        let scored = mir::steering::select_divisor_steering(
            env,
            &transformed,
            &steering,
            &AGGR_SCORE_SCALES,
            work,
            score_budget,
        );
        scored.first().map(|&(eff_sq, _, _)| eff_sq)
    })
    .unwrap_or(0.0);

    ScoredBase {
        eff_sq,
        bad_cont,
        base,
    }
}

/// Looks up `(coeff(c1), coeff(c2))` in a single pass over column-sorted derivation terms.
fn pair_coeffs(deriv: &exact::Derivation, c1: column::Id, c2: column::Id) -> (i128, i128) {
    let stop = c1.max(c2);
    let mut v1 = 0_i128;
    let mut v2 = 0_i128;
    for (col, coeff) in deriv.terms() {
        if col == c1 {
            v1 = coeff;
        }
        if col == c2 {
            v2 = coeff;
        }
        if col >= stop {
            break;
        }
    }

    (v1, v2)
}

fn combine_three_derivations(
    d0: &exact::Derivation,
    d1: &exact::Derivation,
    d2: &exact::Derivation,
    weights: (i128, i128, i128),
    elim: (column::Id, column::Id),
    merge_buf: &mut Vec<(column::Id, i128)>,
) -> Option<exact::Derivation> {
    let (w0, w1, w2) = weights;
    let (v1, v2) = elim;
    if w0 <= 0 || w1 <= 0 || w2 <= 0 {
        return None;
    }
    let rhs01 = d0
        .upper()
        .checked_mul(w0)?
        .checked_add(d1.upper().checked_mul(w1)?)?;
    let rhs = rhs01.checked_add(d2.upper().checked_mul(w2)?)?;

    merge_buf.clear();
    let mut it0 = d0.terms().peekable();
    let mut it1 = d1.terms().peekable();
    let mut it2 = d2.terms().peekable();

    loop {
        let next_col = match (it0.peek(), it1.peek(), it2.peek()) {
            (None, None, None) => break,
            (Some(&(c0, _)), o1, o2) => {
                let mut m = c0;
                if let Some(&(c1, _)) = o1 {
                    m = m.min(c1);
                }
                if let Some(&(c2, _)) = o2 {
                    m = m.min(c2);
                }
                m
            }
            (None, Some(&(c1, _)), Some(&(c2, _))) => c1.min(c2),
            (None, Some(&(c1, _)), None) => c1,
            (None, None, Some(&(c2, _))) => c2,
        };
        let mut step01 = 0_i128;
        if let Some((_, c0)) = it0.next_if(|&(col, _)| col == next_col) {
            step01 = c0.checked_mul(w0)?;
        }
        if let Some((_, c1)) = it1.next_if(|&(col, _)| col == next_col) {
            step01 = step01.checked_add(c1.checked_mul(w1)?)?;
        }
        let mut total = step01;
        if let Some((_, c2)) = it2.next_if(|&(col, _)| col == next_col) {
            total = total.checked_add(c2.checked_mul(w2)?)?;
        }
        if total != 0 {
            if next_col == v1 || next_col == v2 {
                return None;
            }
            merge_buf.push((next_col, total));
        }
    }

    if merge_buf.is_empty() {
        return None;
    }
    exact::Derivation::raw_exact(merge_buf.clone(), rhs)
}

fn solve_two_row_weights(
    c1: i128,
    c2: i128,
    p1: i128,
    q1: i128,
    p2: i128,
    q2: i128,
) -> Option<(i128, i128, i128)> {
    let (wb, w1, w2) = if q1 == 0 && q2 == 0 {
        if (c1 > 0 && p1 >= 0) || (c1 < 0 && p1 <= 0) || (c2 > 0 && p2 >= 0) || (c2 < 0 && p2 <= 0)
        {
            return None;
        }
        let g1 = integer::gcd_u128(c1.unsigned_abs(), p1.unsigned_abs());
        let g2 = integer::gcd_u128(c2.unsigned_abs(), p2.unsigned_abs());
        let d1 = i128::try_from(p1.unsigned_abs() / g1).ok()?;
        let n1 = i128::try_from(c1.unsigned_abs() / g1).ok()?;
        let d2 = i128::try_from(p2.unsigned_abs() / g2).ok()?;
        let n2 = i128::try_from(c2.unsigned_abs() / g2).ok()?;
        let g_lcm = integer::gcd_u128(d1.unsigned_abs(), d2.unsigned_abs());
        let g_lcm_i = i128::try_from(g_lcm).ok().filter(|&v| v > 0)?;
        let wb = (d1 / g_lcm_i).checked_mul(d2)?;
        let w1 = n1.checked_mul(wb / d1)?;
        let w2 = n2.checked_mul(wb / d2)?;
        (wb, w1, w2)
    } else {
        let mut det = p1.checked_mul(p2)?.checked_sub(q1.checked_mul(q2)?)?;
        let mut num1 = q2.checked_mul(c2)?.checked_sub(p2.checked_mul(c1)?)?;
        let mut num2 = q1.checked_mul(c1)?.checked_sub(p1.checked_mul(c2)?)?;
        if det == 0 {
            return None;
        }
        if det < 0 {
            det = det.checked_neg()?;
            num1 = num1.checked_neg()?;
            num2 = num2.checked_neg()?;
        }
        if num1 <= 0 || num2 <= 0 {
            return None;
        }
        let g12 = integer::gcd_u128(det.unsigned_abs(), num1.unsigned_abs());
        let g = integer::gcd_u128(g12, num2.unsigned_abs());
        let g_i128 = i128::try_from(g).ok().filter(|&v| v > 0)?;
        (det / g_i128, num1 / g_i128, num2 / g_i128)
    };

    if wb <= 0
        || w1 <= 0
        || w2 <= 0
        || wb > MAX_TRIPLET_WEIGHT
        || w1 > MAX_TRIPLET_WEIGHT
        || w2 > MAX_TRIPLET_WEIGHT
    {
        return None;
    }
    let m1 = (w1 as f64) / (wb as f64);
    let m2 = (w2 as f64) / (wb as f64);
    if !(MIN_TRIPLET_MULT..=MAX_TRIPLET_MULT).contains(&m1)
        || !(MIN_TRIPLET_MULT..=MAX_TRIPLET_MULT).contains(&m2)
    {
        return None;
    }

    Some((wb, w1, w2))
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_model::kernel::cut;
    use milp_model::kernel::{model, structure};
    use milp_model::policy;

    use crate::control as scheduler;
    use crate::control::round;
    use crate::env as separate;
    use crate::exact;
    use crate::families::mir::aggr as mir_aggr;
    use crate::pool;
    use crate::settings;

    #[test]
    fn triplet_scan_prices_skipped_candidates_without_unpriced_work() {
        let mut b = builder::Builder::new();
        let b0 = b.add_binary().expect("b0");
        let b1 = b.add_binary().expect("b1");
        let b2 = b.add_binary().expect("b2");
        let c1 = b.add_continuous(0, 100).expect("c1");
        let c2 = b.add_continuous(0, 100).expect("c2");
        // Seed row with two unbounded-slack continuous vars c1, c2 and binary b0:
        // c1 + c2 + b0 <= 10
        b.add_linear_domain(
            vec![(c1, 1), (c2, 1), (b0, 1)],
            domain::Range::AtMost(10),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("seed");
        // Tight partner rows using disjoint binaries b1, b2 (so shares_frac_binary is false):
        // -c1 + 2 b1 <= 0, -c2 + 2 b2 <= 0
        b.add_linear_domain(
            vec![(c1, -1), (b1, 2)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("p1");
        b.add_linear_domain(
            vec![(c2, -1), (b2, 2)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("p2");
        b.add_level(
            objective::Sense::Minimize,
            [(b0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides: Vec<_> = prob
            .columns()
            .iter()
            .map(|(_, c)| exact::BoundSides::from_column(c))
            .collect();
        let row_sides: Vec<_> = prob
            .constraints()
            .iter()
            .filter_map(|(_, c)| c.as_linear())
            .map(exact::BoundSides::from_linear_constraint)
            .collect();
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        // b0=0.5, b1=0.5, b2=0.5, c1=1.0, c2=1.0 -> p1 and p2 are tight, seed has positive slack.
        let point = vec![0.5, 0.5, 0.5, 1.0, 1.0];
        let cut_settings = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cut_settings, 10_000, None));

        let mut work = 0_u64;
        let _ =
            mir_aggr::collect_aggregated_bases(&env, separate::BaseSlices::new(&bases), &mut work);
        assert!(work > bases.len() as u64);
    }

    #[test]
    fn aggregation_handles_more_than_four_targets_without_truncation_cliff() {
        let mut b = builder::Builder::new();
        let b0 = b.add_binary().expect("b0");
        let mut conts = Vec::with_capacity(6);
        for _ in 0..6 {
            conts.push(b.add_continuous(0, 100).expect("c"));
        }
        // Seed: sum_{i=0..6} c_i + 10*b0 <= 5
        let mut seed_terms: Vec<_> = conts.iter().map(|&c| (c, 1_i64)).collect();
        seed_terms.push((b0, 10));
        b.add_linear_domain(
            seed_terms,
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("seed");
        for (idx, &c) in conts.iter().enumerate() {
            let b_coeff = if idx == 5 { 3_i64 } else { 4_i64 };
            b.add_linear_domain(
                vec![(c, -25), (b0, b_coeff)],
                domain::Range::AtMost(0),
                constraint::Origin::Model(constraint::Tag::new(
                    10_u32 + u32::try_from(idx).expect("idx"),
                )),
            )
            .expect("partner");
        }
        b.add_level(
            objective::Sense::Minimize,
            [(b0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut det = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let st = structure::Structure::extract_from_model(&km, &mut det);
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        // At b0 = 0.45: c0..c4 = 0.072 (slack 0 on -25*c + 4*b0 <= 0) and c5 = 0.054
        // (slack 0 on -25*c5 + 3*b0 <= 0), so all 6 continuous vars are interior targets.
        let point = vec![0.45, 0.072, 0.072, 0.072, 0.072, 0.072, 0.054];
        let cut_settings = settings::CutSettings::from_policy(policy::CutsPolicy::default());
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cut_settings, 50_000, None));
        let mut work = 0_u64;
        let agg =
            mir_aggr::collect_aggregated_bases(&env, separate::BaseSlices::new(&bases), &mut work);
        assert!(!agg.is_empty());
        assert!(work <= 50_000);
    }

    #[test]
    fn conservation_chain_telescopes_across_k_ladder_and_feeds_cut_round() {
        for k in [3_usize, 4, 6] {
            let mut b = builder::Builder::new();
            let xs: Vec<_> = (0..k).map(|_| b.add_binary().expect("x")).collect();
            let mut zs = Vec::with_capacity(k + 1);
            zs.push(b.add_continuous(0, 25).expect("z0"));
            for _ in 1..=k {
                zs.push(b.add_continuous(0, 25).expect("zk"));
            }
            let weight = match k {
                3 => 10_i64,
                4 => 8_i64,
                _ => 6_i64,
            };
            // z_0 = 0 via tight equality row (giving z_0 degree 2) plus chain rows:
            // z_{t-1} - z_t + weight * x_{t-1} = 0 for t = 1..=k.
            b.add_linear_domain(
                vec![(*zs.first().expect("z0"), 1)],
                domain::Range::Equal(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("z0_fix");
            for (t, (pair, &x)) in zs.windows(2).zip(xs.iter()).enumerate() {
                let (Some(&z_prev), Some(&z_next)) = (pair.first(), pair.get(1)) else {
                    continue;
                };
                b.add_linear_domain(
                    vec![(z_prev, 1), (z_next, -1), (x, weight)],
                    domain::Range::Equal(0),
                    constraint::Origin::Model(constraint::Tag::new(
                        10_u32 + u32::try_from(t).expect("tag"),
                    )),
                )
                .expect("chain_row");
            }
            // Maximize sum x_j so LP puts each x_j = 25 / (k * weight) and z_k = 25.
            b.add_level(
                objective::Sense::Maximize,
                xs.iter().map(|&x| (x, 1)),
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut det =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let st = structure::Structure::extract_from_model(&km, &mut det);
            let col_sides = exact::read_col_bound_sides(&prob);
            let row_sides = exact::read_row_bound_sides(&prob);
            let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());

            let x_val = 25.0_f64 / ((k as f64) * (weight as f64));
            let mut point = vec![x_val; k];
            for t in 0..=k {
                point.push((t as f64) * (weight as f64) * x_val);
            }
            let cut_settings = settings::CutSettings::from_policy(policy::CutsPolicy::default());
            let env = separate::SeparationEnv::new(
                separate::ModelContext::new(&prob, &st),
                separate::RelaxationState::new(&col_sides, &row_sides, &point),
                separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
            )
            .with_control(separate::PassControl::new(cut_settings, 50_000, None));

            let mut work = 0_u64;
            let cons = mir_aggr::chain::collect_conservation_chain_bases(
                &env,
                separate::BaseSlices::new(&bases),
                &mut work,
                50_000,
            )
            .bases;
            assert!(
                !cons.is_empty(),
                "K={k}: expected telescoped pure-integer knapsack base"
            );
            assert!(work > 0 && work <= 50_000);
            let expected_terms: Vec<_> = xs.iter().map(|&x| (x, i128::from(weight))).collect();
            let found_knapsack = cons.iter().find(|base| {
                base.derivation.upper() == 25
                    && base.derivation.terms().collect::<Vec<_>>() == expected_terms
            });
            let ks_base = found_knapsack.expect("telescoped pure-integer knapsack sum p_j x <= 25");
            assert_eq!(ks_base.rows.len(), k);

            // Tiny budget bounds cleanly without blowup.
            let mut tight_work = 0_u64;
            let _ = mir_aggr::chain::collect_conservation_chain_bases(
                &env,
                separate::BaseSlices::new(&bases),
                &mut tight_work,
                2,
            );
            assert!(tight_work <= 3);

            // CutRound feeds telescoped knapsack into Knapsack/Mir/StrongCg and emits pure-integer cut.
            let mut ks_pol = policy::CutsPolicy::default();
            ks_pol.family_bits = (1_u32 << cut::SeparatorSlot::Knapsack.bit())
                | (1_u32 << cut::SeparatorSlot::Mir.bit())
                | (1_u32 << cut::SeparatorSlot::StrongCg.bit());
            let mut cut_pool = pool::CutPool::with_capacity(64);
            let out = round::CutRound::new(ks_pol).run(
                round::CutRoundInput::new(
                    separate::ModelContext::new(&prob, &st),
                    separate::RelaxationState::new(&col_sides, &row_sides, &point),
                    separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
                    scheduler::RoundBudget::new(
                        16,
                        512,
                        clock::DetClock::work_units_to_sub_ticks(8_192),
                    ),
                    settings::CutSettings::from_policy(ks_pol),
                ),
                &[],
                None,
                &mut cut_pool,
                &mut det,
            );
            assert!(
                out.accepted.iter().any(|c| {
                    c.slot() == cut::SeparatorSlot::Knapsack && c.efficacy(&point) > 0.0
                }),
                "K={k}: expected violated Knapsack cut from telescoped chain: {:?}",
                out.accepted
            );
        }
    }

    #[test]
    fn conservation_chain_closes_cycle_and_rejects_degree_three_branch() {
        let mut b = builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let x2 = b.add_binary().expect("x2");
        let z0 = b.add_continuous(0, 10).expect("z0");
        let z1 = b.add_continuous(0, 10).expect("z1");
        let z2 = b.add_continuous(0, 10).expect("z2");
        // Closed cycle:
        // z0 - z1 + 2*x0 = 0
        // z1 - z2 + 2*x1 = 0
        // z2 - z0 + 2*x2 = 1   => sum yields 2*(x0 + x1 + x2) <= 1 (x0+x1+x2 = 0).
        b.add_linear_domain(
            vec![(z0, 1), (z1, -1), (x0, 2)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("c0");
        b.add_linear_domain(
            vec![(z1, 1), (z2, -1), (x1, 2)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("c1");
        b.add_linear_domain(
            vec![(z2, 1), (z0, -1), (x2, 2)],
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("c2");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let bases = separate::collect_base_inequalities(&prob, &row_sides, prob.validity());
        let point = [0.25_f64, 0.25, 0.0, 0.0, 0.5, 1.0];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let mut work = 0_u64;
        let closed = mir_aggr::chain::collect_conservation_chain_bases(
            &env,
            separate::BaseSlices::new(&bases),
            &mut work,
            10_000,
        )
        .bases;
        assert!(
            closed.iter().any(|base| {
                base.derivation.upper() == 1
                    && base.derivation.terms().collect::<Vec<_>>()
                        == vec![(x0, 2), (x1, 2), (x2, 2)]
            }),
            "expected closed-cycle pure-integer base 2*x0+2*x1+2*x2 <= 1: {closed:?}"
        );

        // Now give z1 degree 3 across equalities -> telescoping through z1 must stop.
        let mut b3 = builder::Builder::new();
        let bx0 = b3.add_binary().expect("x0");
        let bx1 = b3.add_binary().expect("x1");
        let bz0 = b3.add_continuous(0, 10).expect("z0");
        let bz1 = b3.add_continuous(0, 10).expect("z1");
        let bz2 = b3.add_continuous(0, 10).expect("z2");
        b3.add_linear_domain(
            vec![(bz0, 1), (bz1, -1), (bx0, 4)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
        b3.add_linear_domain(
            vec![(bz1, 1), (bz2, -1), (bx1, 4)],
            domain::Range::Equal(0),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .expect("r1");
        b3.add_linear_domain(
            vec![(bz1, 1), (bx0, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .expect("r2_deg3");
        b3.add_level(
            objective::Sense::Maximize,
            [(bx0, 1), (bx1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob3 = b3.build().expect("prob3");
        let col3 = exact::read_col_bound_sides(&prob3);
        let row3 = exact::read_row_bound_sides(&prob3);
        let bases3 = separate::collect_base_inequalities(&prob3, &row3, prob3.validity());
        let pt3 = [0.0_f64, 1.0, 0.0, 1.0, 5.0];
        let env3 = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob3, &st),
            separate::RelaxationState::new(&col3, &row3, &pt3),
            separate::SeparationScope::root(prob3.validity(), objective::LevelId::new(0)),
        );
        let mut work3 = 0_u64;
        let blocked = mir_aggr::chain::collect_conservation_chain_bases(
            &env3,
            separate::BaseSlices::new(&bases3),
            &mut work3,
            10_000,
        )
        .bases;
        assert!(
            blocked.is_empty(),
            "degree-3 linking continuous variable must not telescope: {blocked:?}"
        );
    }
}
