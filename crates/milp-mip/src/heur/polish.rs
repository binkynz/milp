//! Bounded end-of-search solution polishing LNS sub-MIP and local sweep.
//!
//! Executes deterministic neighborhood refinement around the active incumbent
//! and ranked [`ledger::CandidatePool`] once search reaches termination or gap
//! triggers under [`policy::PolishMode`], preserving exact verification on the
//! full original model.
//!
//! Follows Rothberg (2007), *An Evolutionary Algorithm for Polishing Mixed Integer
//! Programming Solutions*, INFORMS Journal on Computing 19(4):534-541.

use milp_core::{clock, problem};
use milp_exact::number;

use crate::heur::{interval_sweep, ledger, row_eval, submip, verify};
use crate::kernel::{model, trail};
use crate::{heur, policy};

/// Tuning parameters governing [`run_polish`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolishConfig {
    /// Polishing activation mode (`Off`, `Auto`, or `On`).
    pub mode: policy::PolishMode,
    /// Target fraction of integer coordinates fixed during sub-MIP polishing (per-mille).
    #[deprecated(note = "governed by SubMipPolicy fixing schedule")]
    pub target_fixing_per_mille: u32,
    /// Maximum outer LNS fixing rounds attempted inside budget.
    #[deprecated(note = "governed by DetClock budget in run_polish")]
    pub max_passes: usize,
    /// Active objective level slot for multi-level optimization.
    pub active_slot: usize,
}

impl Default for PolishConfig {
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            mode: policy::PolishMode::Auto,
            target_fixing_per_mille: 500,
            max_passes: 2,
            active_slot: 0,
        }
    }
}

/// Bundled request parameters for [`run_polish`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct PolishRequest<'a> {
    /// Ranked pool of known feasible incumbents supporting consensus fixings.
    pub pool: &'a ledger::CandidatePool,
    /// Optional fallback single incumbent coordinate vector when `pool` is empty.
    pub incumbent: Option<&'a [number::Rational]>,
    /// Heuristic suite policy governing polishing enable switches and LNS caps.
    pub heur_policy: &'a policy::HeurPolicy,
    /// LP bridge policy governing simplex tolerances and budgets.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Polishing configuration controls (`mode`, `target_fixing_per_mille`, `max_passes`).
    pub cfg: PolishConfig,
}

/// Runs bounded solution polishing over `req.pool` (or single `req.incumbent`)
/// within `clock`'s active budget frame.
pub fn run_polish(
    km: &model::Model,
    req: PolishRequest<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let (cand, _) = run_polish_detailed(km, req, cancel, clock)?;

    Ok(cand)
}

pub(crate) fn run_polish_detailed(
    km: &model::Model,
    req: PolishRequest<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<(Option<heur::PrimalCandidate>, u64), heur::HeurError> {
    let pool = req.pool;
    let incumbent = req.incumbent;
    let heur_policy = req.heur_policy;
    let lp_policy = req.lp_policy;
    let cfg = req.cfg;
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
        || heur_policy.polish_submip_enabled == policy::Switch::Off
        || cfg.mode == policy::PolishMode::Off
    {
        return Ok((None, 0));
    }

    let base_vals = if let Some(best_entry) = pool.best() {
        best_entry.candidate.values.as_slice()
    } else if let Some(inc) = incumbent {
        inc
    } else {
        return Ok((None, 0));
    };

    let slot = ledger::RuleFamily::Polish.slot();
    let active_slot = req.cfg.active_slot;
    let obj_coeffs = verify::objective_coeffs_i64_at(km, active_slot);
    let mut best_obj = verify::evaluate_level_objective_exact(km, active_slot, base_vals);
    let mut best_cand: Option<heur::PrimalCandidate> = None;
    let mut total_lp_solves = 0_u64;

    // 1. Fast local coordinate interval sweep polish over incumbent.
    let all_int = base_vals.iter().enumerate().all(|(c, v)| {
        km.columns().get(c).is_some_and(|s| {
            s.integrality == problem::column::Integrality::Continuous || v.is_integer()
        })
    });
    let init_scan_ops = verify::objective_coeffs_ops(km, active_slot)
        .saturating_add(u64::try_from(km.level_terms(active_slot).len()).unwrap_or(0))
        .saturating_add(
            u64::try_from(km.num_cols().saturating_mul(if all_int { 3 } else { 1 })).unwrap_or(0),
        );
    clock.record(clock::CounterFamily::Scan, init_scan_ops.div_ceil(8).max(1));
    if all_int {
        let mut int_seed: Vec<i64> = base_vals
            .iter()
            .map(|r| r.as_i128().and_then(|v| i64::try_from(v).ok()).unwrap_or(0))
            .collect();
        let boxes: Vec<trail::ColBox> = km
            .columns()
            .iter()
            .map(|s| trail::ColBox {
                lower: s.lower,
                upper: s.upper,
                integrality: s.integrality,
            })
            .collect();
        let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(1);
        let fallback_sweep =
            clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(8).max(4_096));
        let init_sweep_cap = clock
            .frame_budget_remaining_sub_ticks()
            .map_or(fallback_sweep, |rem| (rem / 4).max(1));
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(init_sweep_cap));
        if let Some(mut inc) = row_eval::IncrementalRows::from_model(km, &int_seed, &mut frame) {
            let _ = interval_sweep::sweep_in_place(
                km,
                &boxes,
                &mut int_seed,
                &mut inc,
                &obj_coeffs,
                2,
                &mut frame,
            );
        }
        let expired = frame.is_expired();
        let _ = frame.finish();

        if !expired
            && let Some(cand) = verify::complete_and_verify_target(
                km,
                &int_seed,
                lp_policy,
                verify::CompletionTarget::new(
                    heur::CandidateSource::Polish,
                    slot,
                    false,
                    active_slot,
                ),
                cancel,
                clock,
            )?
            && cand.objective < best_obj
        {
            best_obj = cand.objective.clone();
            best_cand = Some(cand);
        }
    }

    // 2. Bounded pool-consensus / partial-fix polishing sub-MIP passes.
    //    `PolishMode::Auto` activates sub-MIP passes only when sub-MIPs are enabled
    //    and either a diverse pool partner exists (consensus fixing) or local
    //    branching polishing is enabled (using tighter single-pass fixing).
    let partner_vals = pool
        .diverse_partner(km)
        .map(|p| p.candidate.values.as_slice());
    #[allow(deprecated)]
    let (run_submip_passes, eff_passes, eff_fixing_pm) = match cfg.mode {
        policy::PolishMode::Off => (false, 0, cfg.target_fixing_per_mille),
        policy::PolishMode::On => (
            heur_policy.submip.enabled == policy::Switch::On,
            cfg.max_passes.max(1),
            cfg.target_fixing_per_mille,
        ),
        policy::PolishMode::Auto => {
            let has_pool_consensus = partner_vals.is_some() || pool.entries().len() >= 2;
            let allowed = heur_policy.submip.enabled == policy::Switch::On
                && (has_pool_consensus
                    || heur_policy.submip.local_branching_enabled == policy::Switch::On);
            let passes = if has_pool_consensus {
                cfg.max_passes.max(1)
            } else {
                1
            };
            let fix_pm = if has_pool_consensus {
                cfg.target_fixing_per_mille
            } else {
                cfg.target_fixing_per_mille.max(650)
            };
            (allowed, passes, fix_pm)
        }
    };

    if !run_submip_passes {
        return Ok((best_cand, total_lp_solves));
    }

    for pass in 0..eff_passes {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let active_ref = best_cand
            .as_ref()
            .map_or(base_vals, |c| c.values.as_slice());

        let mut int_candidates: Vec<(i64, usize, i64)> = Vec::new();
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(km.num_cols().div_ceil(16).max(1)).unwrap_or(1),
        );
        for (c, spec) in km.columns().iter().enumerate() {
            if spec.integrality != problem::column::Integrality::Integer {
                continue;
            }
            let Some(v) = active_ref
                .get(c)
                .and_then(|r| r.as_i128())
                .and_then(|iv| i64::try_from(iv).ok())
            else {
                continue;
            };
            let partner_match = partner_vals
                .and_then(|pv| pv.get(c))
                .and_then(|r| r.as_i128())
                .is_some_and(|pv| pv == i128::from(v));
            let obj_w = obj_coeffs.get(c).copied().unwrap_or(0).abs();
            // Fix consensus coordinates first, or rotate free slices across passes.
            let priority = if partner_match {
                i64::MIN / 2
            } else if (c + pass).is_multiple_of(2) {
                -obj_w
            } else {
                obj_w
            };
            int_candidates.push((priority, c, v));
        }

        if int_candidates.len() < 2 {
            break;
        }
        int_candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(km.num_cols().div_ceil(4).max(1)).unwrap_or(1),
        );

        let target_fix = (int_candidates
            .len()
            .saturating_mul(usize::try_from(eff_fixing_pm.min(900)).unwrap_or(500)))
            / 1_000;
        let fix_count = target_fix
            .max(1)
            .min(int_candidates.len().saturating_sub(1));

        let fixed: Vec<(problem::column::Id, i64)> = int_candidates
            .iter()
            .take(fix_count)
            .filter_map(|&(_, c, v)| km.columns().get(c).map(|s| (s.id, v)))
            .collect();

        let spec = submip::SubMipSpec {
            fixed_integers: fixed,
            tightened_bounds: Vec::new(),
            extra_rows: Vec::new(),
            override_objective: None,
            cutoff_objective_upper: Some(best_obj.clone()),
            source: heur::CandidateSource::Polish,
            slot,
            active_slot,
            stop_mode: submip::SubMipStopMode::ContinueImproving,
        };

        let sub_out =
            submip::run_submip_detailed(km, &spec, None, heur_policy, lp_policy, cancel, clock)?;
        total_lp_solves = total_lp_solves.saturating_add(sub_out.lp_solves);
        if let Some(cand) = sub_out.candidate
            && cand.objective < best_obj
        {
            best_obj = cand.objective.clone();
            best_cand = Some(cand);
        }
    }

    Ok((best_cand, total_lp_solves))
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_exact::number;

    use crate::heur::ledger;
    use crate::kernel::model;
    use crate::{heur, policy};

    #[test]
    fn polish_improves_suboptimal_incumbent_via_submip() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..5).map(|_| b.add_binary().expect("bin")).collect();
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
        let mut pool = ledger::CandidatePool::new(4);
        let inc = vec![
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::one(),
        ];
        pool.insert(
            &km,
            heur::PrimalCandidate {
                values: inc.clone(),
                objective: number::Rational::from(9_i64),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::const_clamped(1),
            },
        );

        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let heur_pol = policy::HeurPolicy::default();
        let lp_pol = policy::LpBridgePolicy::default();
        let improved = super::run_polish(
            &km,
            super::PolishRequest {
                pool: &pool,
                incumbent: Some(&inc),
                heur_policy: &heur_pol,
                lp_policy: &lp_pol,
                cfg: super::PolishConfig {
                    mode: policy::PolishMode::On,
                    ..Default::default()
                },
            },
            None,
            &mut clk,
        )
        .expect("polish ok")
        .expect("improved solution");
        assert!(improved.objective < number::Rational::from(9_i64));
    }
}
