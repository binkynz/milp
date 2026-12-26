//! Search loop of one dive: batch steps, alternate sides, and backjumps out of dead ends.

use milp_core::clock;
use milp_model::kernel::dive;
use milp_model::policy;

use super::super::branch;
use super::{backjump, batch, step};
use crate as heur;
use crate::verify::completion_stage;

/// Limits and reference points that hold for the whole dive.
pub(super) struct SearchPlan<'a> {
    arm: dive::DiveArm,
    incumbent: Option<&'a [f64]>,
    root_point: Option<&'a [f64]>,
    /// Stands in for a missing root point below the first step.
    initial_primal: &'a [f64],
    has_seeded_pseudocosts: bool,
    max_depth: Option<usize>,
    /// Steps a batch size is planned for at most.
    step_limit: usize,
    /// Steps planned for before the first one is measured.
    prior_steps: usize,
    budget_sub_ticks: u64,
    backtrack_cap_sub_ticks: u64,
}

impl<'a> SearchPlan<'a> {
    pub(super) fn new(
        req: &super::super::DiveRequest<'a>,
        opts: &super::super::DiveSuiteOpts<'a>,
        initial_primal: &'a [f64],
        budget_sub_ticks: u64,
    ) -> Self {
        let policy_depth = super::super::planning_depth(req.heur_policy).max(1);
        let (step_limit, backtrack_cap_sub_ticks) = if req.incumbent_f64.is_none() {
            (16, budget_sub_ticks / 2)
        } else {
            (32, budget_sub_ticks / 4)
        };

        Self {
            arm: req.arm,
            incumbent: req.incumbent_f64,
            root_point: opts.hints.root_point,
            initial_primal,
            has_seeded_pseudocosts: opts.hints.pseudocosts.is_some(),
            max_depth: req
                .heur_policy
                .dive_and_pump
                .dive_max_depth
                .map(policy::PositiveCount::as_usize),
            step_limit: policy_depth.min(step_limit),
            prior_steps: policy_depth.min(super::super::MIN_USEFUL_LP_STEPS),
            budget_sub_ticks,
            backtrack_cap_sub_ticks,
        }
    }
}

/// How an attempt to go one step deeper ended.
enum Descent {
    Stepped,
    /// Neither the batch nor the alternate side leads on.
    Stuck,
    Early(completion_stage::RuleOutcome),
}

pub(super) struct DiveSearch<'a> {
    env: &'a step::DiveLpStepEnv<'a>,
    plan: SearchPlan<'a>,
    up_pseudocosts: Vec<f64>,
    down_pseudocosts: Vec<f64>,
    step_cost: batch::StepCost,
    /// Most columns the next step may decide.
    batch_cap: usize,
    path: backjump::StepStack,
    /// Column whose two sides failed last, decided first at the next node.
    last_conflict: Option<usize>,
    /// Other side of a step a backjump returned to.
    forced: Option<branch::BranchChoice>,
    backtrack_sub_ticks: u64,
    start_sub_ticks: u64,
}

impl<'a> DiveSearch<'a> {
    pub(super) fn new(
        env: &'a step::DiveLpStepEnv<'a>,
        plan: SearchPlan<'a>,
        (up_pseudocosts, down_pseudocosts): (Vec<f64>, Vec<f64>),
        step_cost: batch::StepCost,
    ) -> Self {
        Self {
            env,
            plan,
            up_pseudocosts,
            down_pseudocosts,
            step_cost,
            batch_cap: env.km.num_cols().max(1),
            path: backjump::StepStack::default(),
            last_conflict: None,
            forced: None,
            backtrack_sub_ticks: 0,
            start_sub_ticks: 0,
        }
    }

    /// Dives from `node` until no column is open or the work runs out, and leaves `node` at the
    /// last point reached. Returns the outcome of a tail completed along the way, if any.
    pub(super) fn run(
        mut self,
        node: &mut step::DiveNode<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<completion_stage::RuleOutcome>, heur::HeurError> {
        self.start_sub_ticks = clock.spent_sub_ticks();
        let mut open_cols = branch::open_integer_columns(self.env.km, &node.trail, clock);
        for depth in 0_usize.. {
            if self.plan.max_depth.is_some_and(|limit| depth >= limit) || self.is_stopped(clock) {
                break;
            }
            let Some((choices, batch)) = self.choose(node, depth, &mut open_cols, clock) else {
                break;
            };
            match self.descend(node, &choices, batch, clock)? {
                Descent::Stepped => continue,
                Descent::Early(found) => return Ok(Some(found)),
                Descent::Stuck => {}
            }

            if self.is_backtracking_spent() || clock.is_frame_expired() {
                break;
            }
            self.last_conflict = choices.first().map(|c| c.col).or(self.last_conflict);
            if !self.backjump(node, clock)? {
                break;
            }
            open_cols = branch::open_integer_columns(self.env.km, &node.trail, clock);
        }

        Ok(None)
    }

    fn is_stopped(&self, clock: &clock::DetClock) -> bool {
        clock.is_frame_expired() || clock::CancelToken::any_cancelled(self.env.cancel)
    }

    const fn is_backtracking_spent(&self) -> bool {
        self.backtrack_sub_ticks >= self.plan.backtrack_cap_sub_ticks
    }

    const fn work_left(&self, clock: &clock::DetClock) -> u64 {
        self.plan
            .budget_sub_ticks
            .saturating_sub(clock.spent_sub_ticks().saturating_sub(self.start_sub_ticks))
    }

    /// Branching choices at `node`, best first, and how many of them to take in one step.
    /// Returns `None` when every integer column is settled.
    fn choose(
        &mut self,
        node: &step::DiveNode<'_>,
        depth: usize,
        open_cols: &mut Vec<usize>,
        clock: &mut clock::DetClock,
    ) -> Option<(Vec<branch::BranchChoice>, usize)> {
        let score_ctx = branch::BranchScoreInput {
            km: self.env.km,
            st: self.env.st,
            arm: self.plan.arm,
            cur_trail: &node.trail,
            primal: &node.primal,
            root_point: self
                .plan
                .root_point
                .or_else(|| (depth > 0).then_some(self.plan.initial_primal)),
            incumbent: self.plan.incumbent,
            obj_coeffs: self.env.obj_coeffs,
            up_pc: &self.up_pseudocosts,
            down_pc: &self.down_pseudocosts,
            has_seeded_pseudocosts: self.plan.has_seeded_pseudocosts,
        };
        let mut choices = branch::collect_branch_candidates(&score_ctx, open_cols, clock);
        if choices.is_empty() {
            return None;
        }

        let frac_count = choices.len();
        self.path.observe(frac_count);
        if let Some(flip) = self.forced.take() {
            return Some((vec![flip], 1));
        }
        let target_steps = self
            .step_cost
            .affordable_steps(self.work_left(clock), self.plan.prior_steps)
            .min(self.plan.step_limit);
        // The steps left share the open fractional columns, so the last one reaches a leaf.
        let batch = frac_count
            .div_ceil(target_steps)
            .clamp(1, self.batch_cap.min(frac_count).max(1));
        branch::order_top_choices(&mut choices, batch);
        if let Some(at) = self
            .last_conflict
            .and_then(|col| choices.iter().position(|c| c.col == col))
            && let Some(prefix) = choices.get_mut(..=at)
        {
            prefix.rotate_right(1);
        }

        Some((choices, batch))
    }

    /// Takes the first `batch` choices, halving the batch until the step holds, then tries the
    /// other side of a lone choice.
    fn descend(
        &mut self,
        node: &mut step::DiveNode<'_>,
        choices: &[branch::BranchChoice],
        mut batch: usize,
        clock: &mut clock::DetClock,
    ) -> Result<Descent, heur::HeurError> {
        while !self.is_stopped(clock) {
            let prop_cap = self.work_left(clock) / 8;
            let picked = choices.get(..batch).unwrap_or(choices);
            let decisions = match node.try_step(self.env, picked, prop_cap, clock)? {
                step::StepTry::Accepted(mut accepted) => {
                    let begun = accepted.record.begun_sub_ticks;
                    accepted.record.retry = retry_after(batch, choices, &accepted.decisions);
                    self.accept(accepted);
                    self.step_cost
                        .record(clock.spent_sub_ticks().saturating_sub(begun));
                    if batch == self.batch_cap {
                        let ncols = self.env.km.num_cols().max(1);
                        self.batch_cap = self.batch_cap.saturating_mul(2).min(ncols);
                    }
                    return Ok(Descent::Stepped);
                }
                step::StepTry::Early(found) => return Ok(Descent::Early(found)),
                step::StepTry::Rejected(decisions) => decisions,
            };
            if batch <= 1 {
                // A decision that propagation flipped, or a forced flip, has no side left.
                return match choices.first() {
                    Some(top) if !top.is_settled_by(&decisions) => {
                        self.try_alternate(node, top.flipped(), prop_cap, clock)
                    }
                    _ => Ok(Descent::Stuck),
                };
            }
            batch /= 2;
            self.batch_cap = self.batch_cap.min(batch);
        }

        Ok(Descent::Stuck)
    }

    /// Spends backtracking work on the other side of a failed single choice, if any is left.
    fn try_alternate(
        &mut self,
        node: &mut step::DiveNode<'_>,
        alternate: branch::BranchChoice,
        prop_cap: u64,
        clock: &mut clock::DetClock,
    ) -> Result<Descent, heur::HeurError> {
        if self.is_backtracking_spent() || clock.is_frame_expired() {
            return Ok(Descent::Stuck);
        }
        let begun = clock.spent_sub_ticks();
        match node.try_step(self.env, &[alternate], prop_cap, clock)? {
            step::StepTry::Accepted(accepted) => {
                self.accept(accepted);
                Ok(Descent::Stepped)
            }
            step::StepTry::Early(found) => Ok(Descent::Early(found)),
            step::StepTry::Rejected(_) => {
                self.charge_backtracking(begun, clock);
                Ok(Descent::Stuck)
            }
        }
    }

    /// Learns pseudocosts from an accepted step and puts it on the path.
    fn accept(&mut self, accepted: step::AcceptedStep) {
        let gain_per_col = accepted.gain / (accepted.decisions.len().max(1) as f64);
        for decision in &accepted.decisions {
            branch::update_dive_pseudocost(
                decision.col,
                decision.side,
                decision.value,
                decision.prev_x,
                gain_per_col,
                &mut self.up_pseudocosts,
                &mut self.down_pseudocosts,
            );
        }
        self.path.push(accepted.record);
        self.last_conflict = None;
    }

    /// Returns `node` to an earlier step with a retry left. Returns `false` if there is none.
    fn backjump(
        &mut self,
        node: &mut step::DiveNode<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<bool, heur::HeurError> {
        let state = backjump::DiveState {
            lp: &mut *node.lp,
            trail: &mut node.trail,
            prop: &mut node.prop,
            synced_lp_len: &mut node.synced_lp_len,
        };
        let Some(landed) = self.path.backjump(state, clock)? else {
            return Ok(false);
        };
        // Work below the abandoned step is spent backtracking budget.
        self.charge_backtracking(landed.begun_sub_ticks, clock);
        node.primal = landed.primal;
        node.obj = landed.obj;
        match landed.retry {
            backjump::Retry::Smaller(cap) => self.batch_cap = cap.max(1),
            backjump::Retry::Flip(choice) => self.forced = Some(choice),
            backjump::Retry::Exhausted => {}
        }

        Ok(true)
    }

    const fn charge_backtracking(&mut self, begun_sub_ticks: u64, clock: &clock::DetClock) {
        self.backtrack_sub_ticks = self
            .backtrack_sub_ticks
            .saturating_add(clock.spent_sub_ticks().saturating_sub(begun_sub_ticks));
    }
}

/// What a step over the first `batch` choices leaves to try once the subtree below it fails.
fn retry_after(
    batch: usize,
    choices: &[branch::BranchChoice],
    decisions: &[batch::BatchDecision],
) -> backjump::Retry {
    match (batch, choices.first()) {
        (2.., _) => backjump::Retry::Smaller(batch / 2),
        (_, Some(lead)) if !lead.is_settled_by(decisions) => backjump::Retry::Flip(lead.flipped()),
        _ => backjump::Retry::Exhausted,
    }
}
