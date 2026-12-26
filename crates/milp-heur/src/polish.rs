//! Bounded end-of-search solution polishing LNS sub-MIP and local sweep.
//!
//! Executes deterministic neighborhood refinement around the active incumbent
//! and ranked [`pool::CandidatePool`] once search reaches termination or gap
//! triggers under [`policy::PolishMode`], preserving exact verification on the
//! full original model.
//!
//! Follows Rothberg (2007), *An Evolutionary Algorithm for Polishing Mixed Integer
//! Programming Solutions*, INFORMS Journal on Computing 19(4):534-541.

use milp_core::{clock, problem};
use milp_exact::number;
use milp_model::kernel::{model, trail};
use milp_model::policy;

use crate as heur;
use crate::{interval_sweep, pool, row_eval, submip, verify};

const POLISH_TARGET_FIXING_PER_MILLE: usize = 500;
const POLISH_LONE_FIXING_PER_MILLE: usize = 650;
const POLISH_MAX_PASSES: usize = 2;

/// Tuning parameters governing [`run_polish`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolishConfig {
    /// Polishing activation mode (`Off`, `Auto`, or `On`).
    pub mode: policy::PolishMode,
    /// Active objective level slot for multi-level optimization.
    pub active_slot: usize,
}

impl Default for PolishConfig {
    fn default() -> Self {
        Self {
            mode: policy::PolishMode::Auto,
            active_slot: 0,
        }
    }
}

/// Bundled request parameters for [`run_polish`].
#[derive(Clone, Copy)]
pub struct PolishRequest<'a> {
    /// Ranked pool of known feasible incumbents supporting consensus fixings.
    pub pool: &'a pool::CandidatePool,
    /// Optional fallback single incumbent coordinate vector when `pool` is empty.
    pub incumbent: Option<&'a [number::Rational]>,
    /// Heuristic suite policy governing polishing enable switches and LNS caps.
    pub heur_policy: &'a policy::HeurPolicy,
    /// LP bridge policy governing simplex tolerances and budgets.
    pub lp_policy: &'a policy::LpBridgePolicy,
    /// Polishing configuration controls (`mode`, `active_slot`).
    pub cfg: PolishConfig,
    /// Optional sub-MIP presolver injected by the search layer.
    pub sub_presolver: Option<&'a dyn crate::sub_presolve::SubPresolver>,
    /// Optional sequential inline sub-MIP runner injected by the search layer.
    pub sub_solver: Option<&'a dyn submip::SubSolveRunner>,
}

impl std::fmt::Debug for PolishRequest<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolishRequest")
            .field("pool", &self.pool)
            .field("incumbent", &self.incumbent)
            .field("heur_policy", &self.heur_policy)
            .field("lp_policy", &self.lp_policy)
            .field("cfg", &self.cfg)
            .field("sub_presolver", &self.sub_presolver.is_some())
            .field("sub_solver", &self.sub_solver.is_some())
            .finish()
    }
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
    if clock.is_frame_expired()
        || clock::CancelToken::any_cancelled(cancel)
        || req.cfg.mode == policy::PolishMode::Off
    {
        return Ok((None, 0));
    }
    let pooled = req.pool.best().map(|e| e.candidate.values.as_slice());
    let Some(start) = pooled.or(req.incumbent) else {
        return Ok((None, 0));
    };

    let mut polisher = Polisher {
        km,
        obj_coeffs: verify::objective_coeffs_i64_at(km, req.cfg.active_slot),
        start,
        best_obj: verify::evaluate_level_objective_exact(km, req.cfg.active_slot, start),
        best: None,
        req,
        cancel,
    };
    polisher.sweep_start(clock)?;
    let lp_solves = polisher.run_passes(clock)?;

    Ok((polisher.best, lp_solves))
}

/// How many sub-MIP passes run and the share of integers each fixes.
struct PassPlan {
    passes: usize,
    fixing_per_mille: usize,
}

impl PassPlan {
    /// The plan of `req`, or `None` when no pass runs. [`policy::PolishMode::Auto`] needs a second
    /// pooled point or local branching, and fixes more in a single pass without the former.
    fn new(req: &PolishRequest<'_>, has_partner: bool) -> Option<Self> {
        let submip = &req.heur_policy.submip;
        if submip.enabled != policy::Switch::On {
            return None;
        }
        let consensus = Self {
            passes: POLISH_MAX_PASSES,
            fixing_per_mille: POLISH_TARGET_FIXING_PER_MILLE,
        };

        match req.cfg.mode {
            policy::PolishMode::On => Some(consensus),
            policy::PolishMode::Auto if has_partner || req.pool.entries().len() >= 2 => {
                Some(consensus)
            }
            policy::PolishMode::Auto if submip.local_branching_enabled == policy::Switch::On => {
                Some(Self {
                    passes: 1,
                    fixing_per_mille: POLISH_LONE_FIXING_PER_MILLE,
                })
            }
            _ => None,
        }
    }
}

/// The best point so far and what improves it.
struct Polisher<'a> {
    km: &'a model::Model,
    req: PolishRequest<'a>,
    cancel: Option<&'a clock::CancelToken>,
    obj_coeffs: Vec<i64>,
    start: &'a [number::Rational],
    best_obj: number::Rational,
    /// The best point found, once one beats `start`.
    best: Option<heur::PrimalCandidate>,
}

impl Polisher<'_> {
    fn keep_if_better(&mut self, cand: Option<heur::PrimalCandidate>) {
        if let Some(cand) = cand
            && cand.objective < self.best_obj
        {
            self.best_obj = cand.objective.clone();
            self.best = Some(cand);
        }
    }

    /// Moves the start one coordinate at a time, if its integer columns are integral.
    fn sweep_start(&mut self, clock: &mut clock::DetClock) -> Result<(), heur::HeurError> {
        let km = self.km;
        let active_slot = self.req.cfg.active_slot;
        let all_int = self.start.iter().enumerate().all(|(c, v)| {
            km.columns().get(c).is_some_and(|s| {
                s.integrality == problem::column::Integrality::Continuous || v.is_integer()
            })
        });
        let col_ops = km.num_cols().saturating_mul(if all_int { 3 } else { 1 });
        let scan_ops = verify::objective_coeffs_ops(km, active_slot)
            .saturating_add(u64::try_from(km.level_terms(active_slot).len()).unwrap_or(0))
            .saturating_add(u64::try_from(col_ops).unwrap_or(0));
        clock.record(clock::CounterFamily::Scan, scan_ops.div_ceil(8).max(1));
        if !all_int {
            return Ok(());
        }

        let mut vals: Vec<i64> = self
            .start
            .iter()
            .map(|r| verify::rational_to_i64(r).unwrap_or(0))
            .collect();
        if !self.sweep_values(&mut vals, clock) {
            return Ok(());
        }
        let cand = verify::complete_and_verify_target(
            km,
            &vals,
            self.req.lp_policy,
            verify::completion_stage::CompletionTarget::new(
                heur::CandidateSource::Polish,
                Some(heur::RuleFamily::Polish),
                false,
                active_slot,
            ),
            self.cancel,
            clock,
        )?;
        self.keep_if_better(cand);

        Ok(())
    }

    /// Sweeps `vals` in a frame of its own. Returns `false` when that frame expired.
    fn sweep_values(&self, vals: &mut [i64], clock: &mut clock::DetClock) -> bool {
        let boxes: Vec<trail::ColBox> = self
            .km
            .columns()
            .iter()
            .map(|s| trail::ColBox {
                lower: s.lower,
                upper: s.upper,
                integrality: s.integrality,
            })
            .collect();
        let nnz = u64::try_from(self.km.total_nnz().max(1)).unwrap_or(1);
        let fallback_cap =
            clock::DetClock::work_units_to_sub_ticks(nnz.saturating_mul(8).max(4_096));
        let cap = clock
            .frame_budget_remaining_sub_ticks()
            .map_or(fallback_cap, |rem| (rem / 4).max(1));
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(cap));
        if let Some(mut rows) = row_eval::IncrementalRows::from_model(self.km, vals, &mut frame) {
            interval_sweep::sweep_in_place(
                self.km,
                &boxes,
                vals,
                &mut rows,
                &self.obj_coeffs,
                2,
                &mut frame,
            );
        }

        !frame.is_expired()
    }

    /// Solves sub-MIPs with part of the best point fixed. Returns the LP solves they took.
    fn run_passes(&mut self, clock: &mut clock::DetClock) -> Result<u64, heur::HeurError> {
        let req = self.req;
        let partner = req
            .pool
            .diverse_partner(self.km)
            .map(|p| p.candidate.values.as_slice());
        let Some(plan) = PassPlan::new(&req, partner.is_some()) else {
            return Ok(0);
        };

        let mut lp_solves = 0_u64;
        for pass in 0..plan.passes {
            if clock.is_frame_expired() || clock::CancelToken::any_cancelled(self.cancel) {
                break;
            }
            let Some(fixed_integers) = self.pass_fixings(partner, pass, &plan, clock) else {
                break;
            };
            let spec = submip::SubMipSpec {
                fixed_integers,
                tightened_bounds: Vec::new(),
                extra_rows: Vec::new(),
                override_objective: None,
                cutoff_objective_upper: Some(self.best_obj.clone()),
                source: heur::CandidateSource::Polish,
                rule: Some(heur::RuleFamily::Polish),
                active_slot: req.cfg.active_slot,
                stop_mode: submip::SubMipStopMode::ContinueImproving,
            };
            let extras = submip::SubMipExtraInput::with_presolver(
                None,
                submip::SubMipSearchMode::Optimality,
                req.sub_presolver,
            )
            .with_sub_solver(req.sub_solver);
            let out = submip::run_submip_with_extras(
                self.km,
                &spec,
                extras,
                req.heur_policy,
                req.lp_policy,
                self.cancel,
                clock,
            )?;
            lp_solves = lp_solves.saturating_add(out.lp_solves);
            self.keep_if_better(out.candidate);
        }

        Ok(lp_solves)
    }

    /// Integer columns that `pass` fixes at the best point: those that agree with `partner` first,
    /// the others by cost in an order that alternates between passes. `None` when fewer than two
    /// columns have a value.
    fn pass_fixings(
        &self,
        partner: Option<&[number::Rational]>,
        pass: usize,
        plan: &PassPlan,
        clock: &mut clock::DetClock,
    ) -> Option<Vec<(problem::column::Id, i64)>> {
        let point = self.best.as_ref().map_or(self.start, |c| &c.values);
        clock.record_scan(self.km.num_cols().div_ceil(16).max(1));
        let mut cands: Vec<(i64, problem::column::Id, i64)> = Vec::new();
        for (c, spec) in self.km.columns().iter().enumerate() {
            if spec.integrality != problem::column::Integrality::Integer {
                continue;
            }
            let Some(val) = point.get(c).and_then(verify::rational_to_i64) else {
                continue;
            };
            let partner_val = partner
                .and_then(|p| p.get(c))
                .and_then(verify::rational_to_i64);
            let cost = self.obj_coeffs.get(c).copied().unwrap_or(0).abs();
            let priority = if partner_val == Some(val) {
                i64::MIN / 2
            } else if (c + pass).is_multiple_of(2) {
                -cost
            } else {
                cost
            };
            cands.push((priority, spec.id, val));
        }
        if cands.len() < 2 {
            return None;
        }
        cands.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        clock.record_scan(self.km.num_cols().div_ceil(4).max(1));
        let fix_count = (cands.len().saturating_mul(plan.fixing_per_mille) / 1_000)
            .clamp(1, cands.len().saturating_sub(1));

        Some(
            cands
                .into_iter()
                .take(fix_count)
                .map(|(_, col, val)| (col, val))
                .collect(),
        )
    }
}
