//! Pure mapping from public user-intent [`super::Options`] onto validated engine policies.

#![deny(dead_code)]

use milp_core::{clock, problem};
use milp_model::policy as mip_policy;
use milp_simplex::policy as simplex_policy;

use crate::exec;
use crate::options;

/// Complete low-level policies derived purely from user [`super::Options`].
#[derive(Clone, Debug)]
pub(crate) struct DerivedPolicies {
    pub(crate) mip: mip_policy::MipPolicy,
    pub(crate) simplex: simplex_policy::SimplexPolicy,
    pub(crate) level_policies: Vec<(problem::objective::LevelId, mip_policy::MipPolicy)>,
}

struct MipDerivationParams<'a> {
    limits: &'a options::Limits,
    execution: &'a exec::Execution,
    seed: options::Seed,
    unsettled: options::UnsettledPolicy,
    emphasis: options::Emphasis,
    cert_requested: bool,
}

fn build_mip_policy(
    params: &MipDerivationParams<'_>,
    level_limits: Option<&options::Limits>,
) -> Result<mip_policy::MipPolicy, options::OptionsError> {
    let mut mip = mip_policy::MipPolicy::default();
    apply_emphasis(&mut mip, params.emphasis);
    apply_limits(&mut mip, params.limits, level_limits)?;

    mip.execution.seed = params.seed.get();
    mip.execution.workers = mip_policy::WorkerCount::new(params.execution.workers().get())
        .map_err(|e| options::OptionsError::InvalidPolicy {
            detail: e.to_string(),
        })?;
    mip.search.lex_hold.unsettled_exact = match params.unsettled {
        options::UnsettledPolicy::Stop => mip_policy::UnsettledExactMode::Stop,
        options::UnsettledPolicy::DropHold => mip_policy::UnsettledExactMode::DropHold,
    };

    if params.cert_requested {
        mip.cert.mode = if cfg!(feature = "vipr") {
            mip_policy::CertifiedMode::Vipr
        } else {
            mip_policy::CertifiedMode::Checked
        };
        mip.cert.verify_closed_leaves = mip_policy::Switch::On;
        mip.cert.verify_incumbents = mip_policy::Switch::On;
        mip.cert.farkas_conflict_proofs = mip_policy::Switch::On;
        mip.lp_bridge.bound_evaluation = mip_policy::BoundEvalMode::Each;
        if cfg!(feature = "vipr") {
            mip.kernel.conflict_clauses = mip_policy::Switch::Off;
            mip.presolve.enabled = mip_policy::Switch::Off;
            mip.cuts.enabled = mip_policy::Switch::Off;
            mip.symmetry.enabled = mip_policy::Switch::Off;
        }
    }

    mip.validate()
        .map_err(|e| options::OptionsError::InvalidPolicy {
            detail: e.to_string(),
        })?;

    Ok(mip)
}

/// Maps public user-intent [`super::Options`] (and optional [`super::Certification`] override) in one pure
/// function onto validated exhaustive [`mip_policy::MipPolicy`], per-level policy overrides, and
/// [`simplex_policy::SimplexPolicy`].
pub(crate) fn derive_policies(
    options: &options::Options,
    certified: Option<&options::Certification>,
) -> Result<DerivedPolicies, options::OptionsError> {
    let cert_requested = certified.is_some() || options.certification.is_some();
    let base_params = MipDerivationParams {
        limits: &options.limits,
        execution: &options.execution,
        seed: options.seed,
        unsettled: options.unsettled,
        emphasis: options.emphasis,
        cert_requested,
    };

    let mip = build_mip_policy(&base_params, None)?;
    let mut level_policies = Vec::with_capacity(options.level_overrides.len());
    for (&level_id, ov) in &options.level_overrides {
        let level_params = MipDerivationParams {
            emphasis: ov.emphasis.unwrap_or(options.emphasis),
            unsettled: ov.unsettled.unwrap_or(options.unsettled),
            ..base_params
        };
        let level_mip = build_mip_policy(&level_params, ov.limits.as_ref())?;
        level_policies.push((level_id.to_core(), level_mip));
    }

    let mut simplex = mip.lp_bridge.to_simplex_policy();
    simplex.perturbation.seed = options.seed.get();

    Ok(DerivedPolicies {
        mip,
        simplex,
        level_policies,
    })
}

fn apply_emphasis(mip: &mut mip_policy::MipPolicy, emphasis: options::Emphasis) {
    match emphasis {
        options::Emphasis::Balanced => {}
        options::Emphasis::Feasibility => {
            mip.presolve.enabled = mip_policy::Switch::On;
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Conservative;
            mip.heur.enabled = mip_policy::Switch::On;
            mip.search.epoch.polish = mip_policy::PolishPolicy::On {
                budget: mip_policy::PolishPolicy::DEFAULT_BUDGET,
            };
        }
        options::Emphasis::Optimality => {
            mip.presolve.enabled = mip_policy::Switch::On;
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Aggressive;
            mip.heur.enabled = mip_policy::Switch::On;
            mip.search.epoch.polish = mip_policy::PolishPolicy::On {
                budget: mip_policy::PolishPolicy::DEFAULT_BUDGET,
            };
        }
        options::Emphasis::BestBound => {
            mip.presolve.enabled = mip_policy::Switch::On;
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Aggressive;
            mip.cuts.root_rounds = mip_policy::BoundCount::const_new(24);
            mip.cuts.node_rounds = mip_policy::BoundCount::const_new(2);
            apply_heuristics(mip, options::Heuristics::Light);
        }
        options::Emphasis::Fast => {
            mip.presolve.enabled = mip_policy::Switch::On;
            mip.presolve.budget.rounds = mip_policy::PositiveCount::const_new(3);
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Conservative;
            mip.cuts.root_rounds = mip_policy::BoundCount::const_new(6);
            mip.heur.enabled = mip_policy::Switch::On;
            mip.heur.dive_and_pump.dive_max_depth = Some(mip_policy::PositiveCount::const_new(4));
        }
        options::Emphasis::Thorough => {
            mip.presolve.enabled = mip_policy::Switch::On;
            mip.presolve.budget.rounds = mip_policy::PositiveCount::const_new(16);
            mip.presolve.strengthen = mip_policy::Switch::On;
            mip.presolve.structure = mip_policy::Switch::On;
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Aggressive;
            mip.cuts.root_rounds = mip_policy::BoundCount::const_new(24);
            mip.cuts.node_rounds = mip_policy::BoundCount::const_new(2);
            mip.heur.enabled = mip_policy::Switch::On;
            mip.search.epoch.polish = mip_policy::PolishPolicy::On {
                budget: mip_policy::PolishPolicy::DEFAULT_BUDGET,
            };
        }
        options::Emphasis::SearchOnly => {
            mip.heur.enabled = mip_policy::Switch::Off;
            mip.search.before_lp_gate.enabled = mip_policy::Switch::Off;
            mip.search.epoch.polish = mip_policy::PolishPolicy::Off;
        }
        options::Emphasis::Minimal => {
            mip.presolve.enabled = mip_policy::Switch::Off;
            mip.symmetry.enabled = mip_policy::Switch::Off;
            mip.cuts.enabled = mip_policy::Switch::Off;
            mip.heur.enabled = mip_policy::Switch::Off;
            mip.search.before_lp_gate.enabled = mip_policy::Switch::Off;
            mip.search.par_root.enabled = mip_policy::Switch::Off;
            mip.search.epoch.polish = mip_policy::PolishPolicy::Off;
        }
        options::Emphasis::Custom {
            presolve,
            cuts,
            heuristics,
        } => {
            apply_presolve(mip, presolve);
            apply_cuts(mip, cuts);
            apply_heuristics(mip, heuristics);
        }
    }
}

fn apply_presolve(mip: &mut mip_policy::MipPolicy, presolve: options::Presolve) {
    match presolve {
        options::Presolve::Off => mip.presolve.enabled = mip_policy::Switch::Off,
        options::Presolve::Enabled => mip.presolve.enabled = mip_policy::Switch::On,
    }
}

fn apply_cuts(mip: &mut mip_policy::MipPolicy, cuts: options::Cuts) {
    match cuts {
        options::Cuts::Off => mip.cuts.enabled = mip_policy::Switch::Off,
        options::Cuts::Conservative => {
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Conservative;
        }
        options::Cuts::Standard => {
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Balanced;
        }
        options::Cuts::Aggressive => {
            mip.cuts.enabled = mip_policy::Switch::On;
            mip.cuts.strategy = mip_policy::CutStrategy::Aggressive;
        }
    }
}

fn apply_heuristics(mip: &mut mip_policy::MipPolicy, heuristics: options::Heuristics) {
    match heuristics {
        options::Heuristics::Off => {
            mip.heur.enabled = mip_policy::Switch::Off;
            mip.search.before_lp_gate.enabled = mip_policy::Switch::Off;
            mip.search.epoch.polish = mip_policy::PolishPolicy::Off;
        }
        options::Heuristics::Light => {
            mip.heur.enabled = mip_policy::Switch::On;
            mip.heur.dive_and_pump.dive_max_depth = Some(mip_policy::PositiveCount::const_new(2));
            mip.search.epoch.polish = mip_policy::PolishPolicy::Off;
        }
        options::Heuristics::Standard => {
            mip.heur.enabled = mip_policy::Switch::On;
        }
        options::Heuristics::Aggressive => {
            mip.heur.enabled = mip_policy::Switch::On;
            mip.search.epoch.polish = mip_policy::PolishPolicy::On {
                budget: mip_policy::PolishPolicy::DEFAULT_BUDGET,
            };
        }
    }
}

fn apply_limits(
    mip: &mut mip_policy::MipPolicy,
    global_limits: &options::Limits,
    level_limits: Option<&options::Limits>,
) -> Result<(), options::OptionsError> {
    mip.execution.work_limit = global_limits.work.map(|units| {
        mip_policy::DetBudget::from_sub_ticks(clock::DetClock::work_units_to_sub_ticks(units.get()))
    });
    mip.search.budgets.node_limit = global_limits
        .nodes
        .map(|nodes| {
            mip_policy::PositiveU64::new(nodes.get(), "node_limit").map_err(|e| {
                options::OptionsError::InvalidPolicy {
                    detail: e.to_string(),
                }
            })
        })
        .transpose()?;
    mip.search.budgets.solution_limit = global_limits
        .solutions
        .map(|sols| {
            mip_policy::PositiveCount::new(sols.get(), "solution_limit").map_err(|e| {
                options::OptionsError::InvalidPolicy {
                    detail: e.to_string(),
                }
            })
        })
        .transpose()?;
    mip.search.epoch.tree_memory_limit =
        mip_policy::TreeMemoryBytes::new(global_limits.tree_memory.as_bytes()).map_err(|e| {
            options::OptionsError::InvalidPolicy {
                detail: e.to_string(),
            }
        })?;

    if let Some(lvl) = level_limits {
        if let Some(units) = lvl.work {
            mip.search.budgets.level_work_limit = Some(mip_policy::DetBudget::from_sub_ticks(
                clock::DetClock::work_units_to_sub_ticks(units.get()),
            ));
        }
        if let Some(nodes) = lvl.nodes {
            let lvl_nodes =
                mip_policy::PositiveU64::new(nodes.get(), "node_limit").map_err(|e| {
                    options::OptionsError::InvalidPolicy {
                        detail: e.to_string(),
                    }
                })?;
            mip.search.budgets.node_limit = Some(match mip.search.budgets.node_limit {
                Some(global_n) if global_n.get() < lvl_nodes.get() => global_n,
                _ => lvl_nodes,
            });
        }
        if let Some(sols) = lvl.solutions {
            let lvl_sols =
                mip_policy::PositiveCount::new(sols.get(), "solution_limit").map_err(|e| {
                    options::OptionsError::InvalidPolicy {
                        detail: e.to_string(),
                    }
                })?;
            mip.search.budgets.solution_limit = Some(match mip.search.budgets.solution_limit {
                Some(global_s) if global_s.get() < lvl_sols.get() => global_s,
                _ => lvl_sols,
            });
        }
        let lvl_mem =
            mip_policy::TreeMemoryBytes::new(lvl.tree_memory.as_bytes()).map_err(|e| {
                options::OptionsError::InvalidPolicy {
                    detail: e.to_string(),
                }
            })?;
        if lvl_mem.get() < mip.search.epoch.tree_memory_limit.get() {
            mip.search.epoch.tree_memory_limit = lvl_mem;
        }
    }

    Ok(())
}
