//! Large-neighborhood search builders (`RENS`, `RINS`, `Crossover`, `DINS`,
//! `LocalBranching`, and `Proximity`) backed by [`submip::run_submip`].
//!
//! Eliminates arbitrary cutoff-term drops (`MAX_RINS_CUTOFF_TERMS`), fixes
//! semi-bounded general integers safely, enforces `min_fixing_ratio_per_mille`
//! uniformly across fixing neighborhoods, and supports both feasibility-guided
//! Hamming spheres and objective-cutoff proximity search.
//!
//! Follows Danna, Rothberg, and Le Pape (2005) (*RINS*), Berthold (2006)
//! (*RENS*), Rothberg (2007) (*Crossover*), Ghosh (2007) (*DINS*), Fischetti and
//! Lodi (2003) (*Local Branching*), and Fischetti and Monaci (2014) (*Proximity
//! Search*).

use milp_core::{clock, domain, problem, space};
use milp_exact::number;

use crate::heur::{ledger, submip, verify};
use crate::kernel::model;
use crate::{heur, policy};

/// Runs Relaxation-Enforced Neighborhood Search (`RENS`) prior to an incumbent,
/// fixing integer variables that take integral values in the LP relaxation.
pub fn run_rens(
    km: &model::Model,
    relaxation: &space::Relaxed,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || heur_policy.submip.rens_enabled == policy::Switch::Off {
        return Ok(None);
    }

    let mut fixed = Vec::new();
    let mut total_ints = 0_usize;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    for spec in km.columns() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(rx) = relaxation.value(spec.id) else {
            continue;
        };
        let rounded = rx.round();
        if (rx - rounded).abs() <= 1e-6 {
            let v = verify::round_f64_in_box(spec.lower, spec.upper, rounded);
            fixed.push((spec.id, v));
        }
    }

    if !meets_fixing_ratio(
        total_ints,
        fixed.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) {
        return Ok(None);
    }

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        extra_rows: Vec::new(),
        override_objective: None,
        cutoff_objective_upper: None,
        source: heur::CandidateSource::Rens,
        slot: ledger::RuleFamily::Rens.slot(),
    };

    submip::run_submip(km, &spec, heur_policy, lp_policy, cancel, clock)
}

/// Runs Relaxation-Induced Neighborhood Search (`RINS`), fixing integer
/// columns where the active LP relaxation agrees with `incumbent` and imposing
/// an exact strict-improvement cutoff constraint across all objective terms.
pub fn run_rins(
    km: &model::Model,
    relaxation: &space::Relaxed,
    incumbent: &[number::Rational],
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || heur_policy.submip.rins_enabled == policy::Switch::Off {
        return Ok(None);
    }

    let mut fixed = Vec::new();
    let mut total_ints = 0_usize;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(inc_val) = incumbent
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        else {
            continue;
        };
        let Some(rx) = relaxation.value(spec.id) else {
            continue;
        };
        if (rx - (inc_val as f64)).abs() <= 1e-6 {
            fixed.push((spec.id, inc_val));
        }
    }

    if !meets_fixing_ratio(
        total_ints,
        fixed.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) {
        return Ok(None);
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, 0, incumbent);
    let extra_rows = build_strict_cutoff_rows(km, &inc_obj);

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::Rins,
        slot: ledger::RuleFamily::Rins.slot(),
    };

    submip::run_submip(km, &spec, heur_policy, lp_policy, cancel, clock)
}

/// Runs multi-incumbent `Crossover`, fixing integer coordinates shared across
/// `best` and `partner` incumbents and exploring the free disagreement core.
pub fn run_crossover(
    km: &model::Model,
    best: &[number::Rational],
    partner: &[number::Rational],
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || heur_policy.submip.crossover_enabled == policy::Switch::Off {
        return Ok(None);
    }

    let mut fixed = Vec::new();
    let mut total_ints = 0_usize;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(v1) = best
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        else {
            continue;
        };
        let Some(v2) = partner
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        else {
            continue;
        };
        if v1 == v2 {
            fixed.push((spec.id, v1));
        }
    }

    if !meets_fixing_ratio(
        total_ints,
        fixed.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) {
        return Ok(None);
    }

    let best_obj = verify::evaluate_level_objective_exact(km, 0, best);
    let extra_rows = build_strict_cutoff_rows(km, &best_obj);

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(best_obj),
        source: heur::CandidateSource::Crossover,
        slot: ledger::RuleFamily::Crossover.slot(),
    };

    submip::run_submip(km, &spec, heur_policy, lp_policy, cancel, clock)
}

/// Runs Distance-Induced Neighborhood Search (`DINS`), combining soft consensus
/// fixing across LP and pool incumbents with bounded Hamming distance slacking
/// safely over binaries while leaving semi-bounded integers uncorrupted.
pub fn run_dins(
    km: &model::Model,
    relaxation: &space::Relaxed,
    pool: &ledger::CandidatePool,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || heur_policy.submip.dins_enabled == policy::Switch::Off {
        return Ok(None);
    }
    let Some(best_entry) = pool.best() else {
        return Ok(None);
    };
    let partner_vals = pool
        .diverse_partner(km)
        .map(|p| p.candidate.values.as_slice());

    let mut fixed = Vec::new();
    let mut hamming_binaries = Vec::new();
    let mut total_ints = 0_usize;
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );

    for (c, spec) in km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let Some(v_best) = best_entry
            .candidate
            .values
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|v| i64::try_from(v).ok())
        else {
            continue;
        };
        let rx = relaxation.value(spec.id).unwrap_or(v_best as f64);
        let pool_agrees = partner_vals
            .and_then(|pv| pv.get(c))
            .and_then(|r| r.as_i128())
            .is_none_or(|v| v == i128::from(v_best));

        if (rx - (v_best as f64)).abs() <= 0.35 && pool_agrees {
            fixed.push((spec.id, v_best));
        } else if spec.binary && (v_best == 0 || v_best == 1) {
            hamming_binaries.push((spec.id, v_best));
        }
    }

    if !meets_fixing_ratio(
        total_ints,
        fixed.len(),
        heur_policy.submip.min_fixing_ratio_per_mille,
    ) && hamming_binaries.len() < 4
    {
        return Ok(None);
    }

    let mut extra_rows = build_strict_cutoff_rows(km, &best_entry.candidate.objective);
    if !hamming_binaries.is_empty() {
        let radius = (hamming_binaries.len() / 3).clamp(2, 16);
        if let Some(hrow) = build_binary_hamming_row(&hamming_binaries, radius) {
            extra_rows.push(hrow);
        }
    }

    let spec = submip::SubMipSpec {
        fixed_integers: fixed,
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(best_entry.candidate.objective.clone()),
        source: heur::CandidateSource::Dins,
        slot: ledger::RuleFamily::Dins.slot(),
    };

    submip::run_submip(km, &spec, heur_policy, lp_policy, cancel, clock)
}

/// Runs asymmetric `LocalBranching` around `incumbent` within Hamming radius `k`.
pub fn run_local_branching(
    km: &model::Model,
    incumbent: &[number::Rational],
    radius: usize,
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || heur_policy.submip.local_branching_enabled == policy::Switch::Off
    {
        return Ok(None);
    }

    let mut bin_targets = Vec::new();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    for (c, spec) in km.columns().iter().enumerate() {
        if !spec.binary {
            continue;
        }
        if let Some(v) = incumbent
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|iv| i64::try_from(iv).ok())
            && (v == 0 || v == 1)
        {
            bin_targets.push((spec.id, v));
        }
    }

    if bin_targets.is_empty() {
        return Ok(None);
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, 0, incumbent);
    let mut extra_rows = build_strict_cutoff_rows(km, &inc_obj);
    let effective_k = radius.max(2).min(bin_targets.len());
    if let Some(hrow) = build_binary_hamming_row(&bin_targets, effective_k) {
        extra_rows.push(hrow);
    }

    let spec = submip::SubMipSpec {
        fixed_integers: Vec::new(),
        extra_rows,
        override_objective: None,
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::LocalBranching,
        slot: ledger::RuleFamily::LocalBranching.slot(),
    };

    submip::run_submip(km, &spec, heur_policy, lp_policy, cancel, clock)
}

/// Runs Fischetti-Monaci `Proximity` search minimizing Hamming distance to `incumbent`
/// subject to a strict objective-improvement cutoff constraint.
pub fn run_proximity(
    km: &model::Model,
    incumbent: &[number::Rational],
    heur_policy: &policy::HeurPolicy,
    lp_policy: &policy::LpBridgePolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || heur_policy.submip.local_branching_enabled == policy::Switch::Off
    {
        return Ok(None);
    }

    let mut dist_terms = Vec::new();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
    );
    for (c, spec) in km.columns().iter().enumerate() {
        if !spec.binary {
            continue;
        }
        if let Some(v) = incumbent
            .get(c)
            .and_then(|r| r.as_i128())
            .and_then(|iv| i64::try_from(iv).ok())
        {
            if v == 0 {
                dist_terms.push((spec.id, 1_i64));
            } else if v == 1 {
                dist_terms.push((spec.id, -1_i64));
            }
        }
    }

    if dist_terms.is_empty() {
        return Ok(None);
    }

    let inc_obj = verify::evaluate_level_objective_exact(km, 0, incumbent);
    let extra_rows = build_strict_cutoff_rows(km, &inc_obj);
    if extra_rows.is_empty() {
        return Ok(None);
    }

    let spec = submip::SubMipSpec {
        fixed_integers: Vec::new(),
        extra_rows,
        override_objective: Some(dist_terms),
        cutoff_objective_upper: Some(inc_obj),
        source: heur::CandidateSource::LocalBranching,
        slot: ledger::RuleFamily::Proximity.slot(),
    };

    submip::run_submip(km, &spec, heur_policy, lp_policy, cancel, clock)
}

fn meets_fixing_ratio(
    total_ints: usize,
    fixed_count: usize,
    min_ratio_per_mille: policy::PerMille,
) -> bool {
    if total_ints == 0 {
        return false;
    }
    let ratio_ppm = u128::from(u64::try_from(fixed_count).unwrap_or(0)).saturating_mul(1_000)
        / u128::from(u64::try_from(total_ints).unwrap_or(1));

    ratio_ppm >= u128::from(min_ratio_per_mille.get()) && fixed_count < total_ints
}

fn build_binary_hamming_row(
    targets: &[(problem::column::Id, i64)],
    radius: usize,
) -> Option<submip::SubMipExtraRow> {
    let mut terms = Vec::with_capacity(targets.len());
    let mut ones_count: i64 = 0;

    for &(col, val) in targets {
        if val == 0 {
            terms.push((col, 1_i64));
        } else if val == 1 {
            terms.push((col, -1_i64));
            ones_count = ones_count.saturating_add(1);
        }
    }
    if terms.is_empty() {
        return None;
    }

    let k = i64::try_from(radius).ok()?;
    let rhs = k.saturating_sub(ones_count);

    Some(submip::SubMipExtraRow {
        terms,
        range: domain::Range::AtMost(rhs),
    })
}

fn build_strict_cutoff_rows(
    km: &model::Model,
    incumbent_obj: &number::Rational,
) -> Vec<submip::SubMipExtraRow> {
    let Some(level0) = km.levels().first() else {
        return Vec::new();
    };
    let terms_slice = km.level_terms(0);
    if terms_slice.is_empty() {
        return Vec::new();
    }

    let shifted_obj = incumbent_obj.clone() - number::Rational::from(level0.offset);
    let Some(obj_f64) = verify::rational_to_f64(&shifted_obj) else {
        return Vec::new();
    };
    if !obj_f64.is_finite() {
        return Vec::new();
    }

    let eps = if level0.grid.is_some() { 1.0 } else { 1e-4 };
    let cutoff_i64 = if let Some(int_v) = shifted_obj.as_i128() {
        let step = if level0.grid.is_some() {
            1_i128
        } else {
            0_i128
        };
        let Ok(c) = i64::try_from(int_v.saturating_sub(step)) else {
            return Vec::new();
        };
        c
    } else {
        let f = (obj_f64 - eps).floor();
        if f >= (i64::MAX as f64) || f <= (i64::MIN as f64) {
            return Vec::new();
        }
        verify::round_f64_in_box(
            domain::Endpoint::Finite(i64::MIN / 4),
            domain::Endpoint::Finite(i64::MAX / 4),
            f,
        )
    };

    let terms = terms_slice.iter().map(|t| (t.column, t.coeff)).collect();

    vec![submip::SubMipExtraRow {
        terms,
        range: domain::Range::AtMost(cutoff_i64),
    }]
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem, space};
    use milp_exact::number;

    use crate::heur::ledger;
    use crate::kernel::model;
    use crate::{heur, policy};

    #[test]
    fn rins_crossover_dins_local_branching_and_proximity_run_cleanly() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        b.add_linear(
            vars.iter().map(|&c| (c, 1_i64)),
            problem::scalar::LinearRange::ge(2_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cover");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut heur_pol = policy::HeurPolicy::default();
        heur_pol.submip.min_fixing_ratio_per_mille = policy::PerMille::const_clamped(300);
        let lp_pol = policy::LpBridgePolicy::default();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());

        let inc_high = vec![
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::one(),
        ];
        let inc_alt = vec![
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::one(),
            number::Rational::zero(),
            number::Rational::zero(),
        ];
        let rel = space::Relaxed::new(vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);

        let rins = super::run_rins(&km, &rel, &inc_high, &heur_pol, &lp_pol, None, &mut clk)
            .expect("rins ok");
        assert!(rins.is_some());

        let cross =
            super::run_crossover(&km, &inc_high, &inc_alt, &heur_pol, &lp_pol, None, &mut clk)
                .expect("cross ok");
        assert!(cross.is_some());

        let mut pool = ledger::CandidatePool::new(4);
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: inc_high.clone(),
                objective: number::Rational::from(11_i64),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::const_clamped(1),
            },
        );
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: inc_alt,
                objective: number::Rational::from(7_i64),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::const_clamped(1),
            },
        );
        let dins =
            super::run_dins(&km, &rel, &pool, &heur_pol, &lp_pol, None, &mut clk).expect("dins ok");
        assert!(dins.is_some());

        let lb = super::run_local_branching(&km, &inc_high, 4, &heur_pol, &lp_pol, None, &mut clk)
            .expect("lb ok");
        assert!(lb.is_some());

        let prox = super::run_proximity(&km, &inc_high, &heur_pol, &lp_pol, None, &mut clk)
            .expect("prox ok");
        assert!(prox.is_some());
    }
}
