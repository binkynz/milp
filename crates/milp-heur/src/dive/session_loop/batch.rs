//! Propagation-interleaved batch fixing and step planning between two dive LP re-solves.

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, propagation, structure, trail, trail_scope};

use super::super::branch;
use crate as heur;
use crate::verify;

/// Decision a batch committed, on the side that survived propagation.
pub(super) struct BatchDecision {
    pub(super) col: usize,
    pub(super) side: domain::Side,
    pub(super) value: i64,
    pub(super) prev_x: f64,
}

pub(super) struct BatchCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) primal: &'a [f64],
    pub(super) prop_cap: u64,
}

impl branch::BranchChoice {
    /// The same column decided to its other side only.
    pub(super) const fn flipped(self) -> Self {
        Self {
            primary_side: self.alt_side,
            primary_val: self.alt_val,
            ..self
        }
    }

    /// Whether `decisions` already took this choice's last side, so no flip is left.
    pub(super) fn is_settled_by(&self, decisions: &[BatchDecision]) -> bool {
        (self.primary_side, self.primary_val) == (self.alt_side, self.alt_val)
            || decisions
                .first()
                .is_some_and(|d| (d.side, d.value) == (self.alt_side, self.alt_val))
    }
}

enum DecisionOutcome {
    Kept,
    KeptUnpropagated,
    Conflict,
}

/// Work of one dive step: a prior until the first re-solve, then a halving average of measured
/// steps.
pub(super) struct StepCost {
    est_sub_ticks: u64,
    measured: bool,
}

impl StepCost {
    pub(super) fn from_prior(prior_sub_ticks: u64) -> Self {
        Self {
            est_sub_ticks: prior_sub_ticks.max(1),
            measured: false,
        }
    }

    pub(super) fn record(&mut self, spent_sub_ticks: u64) {
        let spent = spent_sub_ticks.max(1);
        self.est_sub_ticks = if self.measured {
            (self.est_sub_ticks / 2)
                .saturating_add(spent.div_ceil(2))
                .max(1)
        } else {
            spent
        };
        self.measured = true;
    }

    /// Steps that still fit `rem_sub_ticks`. An unmeasured prior is a cold solve, far above a
    /// warm step, so it never plans fewer than `prior_steps`.
    pub(super) fn affordable_steps(&self, rem_sub_ticks: u64, prior_steps: usize) -> usize {
        let fits = usize::try_from(rem_sub_ticks / self.est_sub_ticks).unwrap_or(usize::MAX);
        if self.measured {
            fits.max(1)
        } else {
            fits.max(prior_steps).max(1)
        }
    }
}

fn push_and_propagate(
    ctx: &BatchCtx<'_>,
    literal: trail::Literal,
    scope: &mut trail_scope::PropagationScope<'_>,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<DecisionOutcome, heur::HeurError> {
    if !verify::push_decision_checked(scope.trail_mut(), literal, &"dive::push_decision::batch")? {
        return Ok(DecisionOutcome::Conflict);
    }
    let (tr, prop) = scope.parts();
    match prop.propagate(tr, ctx.st, ctx.level_id, None, frame.clock_mut()) {
        propagation::PropagateOutcome::Consistent { .. } => Ok(DecisionOutcome::Kept),
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            prop.sync_from_trail(tr);
            Ok(DecisionOutcome::KeptUnpropagated)
        }
        propagation::PropagateOutcome::Conflict { .. } => Ok(DecisionOutcome::Conflict),
        propagation::PropagateOutcome::Invariant(err) => Err(err.into()),
    }
}

/// Pushes `choices` in order, propagating each one and flipping it to its alternate side on a
/// conflict. Columns fixed by earlier decisions are skipped, and the batch ends early once
/// `ctx.prop_cap` is spent.
///
/// Returns `None` when both sides of a column conflict.
pub(super) fn fix_batch(
    ctx: &BatchCtx<'_>,
    choices: &[branch::BranchChoice],
    scope: &mut trail_scope::PropagationScope<'_>,
    clock: &mut clock::DetClock,
) -> Result<Option<Vec<BatchDecision>>, heur::HeurError> {
    let mut decisions = Vec::with_capacity(choices.len());
    let mut frame = clock.push_frame_sub_ticks(ctx.prop_cap.max(1));
    for choice in choices {
        if frame.is_expired() && !decisions.is_empty() {
            break;
        }
        let Some(spec) = ctx.km.columns().get(choice.col) else {
            return Ok(None);
        };
        if scope
            .trail()
            .box_of(spec.id)
            .is_some_and(|cbox| cbox.fixed_value().is_some())
        {
            continue;
        }
        let primary = (choice.primary_side, choice.primary_val);
        let alternate = (choice.alt_side, choice.alt_val);
        let sides = [Some(primary), (alternate != primary).then_some(alternate)];
        let mut kept = None;
        for (side, value) in sides.into_iter().flatten() {
            let (tr, prop) = scope.parts();
            let mut probe = trail_scope::PropagationScope::new(tr, prop);
            let literal = trail::Literal {
                column: spec.id,
                side,
                value,
            };
            match push_and_propagate(ctx, literal, &mut probe, &mut frame)? {
                DecisionOutcome::Conflict => probe.rollback_and_record(frame.clock_mut()),
                outcome => {
                    probe.commit();
                    kept = Some((side, value, outcome));
                    break;
                }
            }
        }
        let Some((side, value, outcome)) = kept else {
            let _ = frame.finish();
            return Ok(None);
        };
        decisions.push(BatchDecision {
            col: choice.col,
            side,
            value,
            prev_x: ctx.primal.get(choice.col).copied().unwrap_or(0.0),
        });
        if matches!(outcome, DecisionOutcome::KeptUnpropagated) {
            break;
        }
    }
    let _ = frame.finish();

    Ok(Some(decisions))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, propagation, structure, trail, trail_scope};

    use super::branch;

    fn binary_model(ncols: usize, rows: &[(&[usize], domain::Range)]) -> Arc<model::Model> {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..ncols).map(|_| b.add_binary().expect("col")).collect();
        for (tag, (members, range)) in rows.iter().enumerate() {
            b.add_linear_domain(
                members
                    .iter()
                    .map(|&c| (*cols.get(c).expect("member"), 1_i64))
                    .collect::<Vec<_>>(),
                *range,
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(tag).expect("tag"),
                )),
            )
            .expect("row");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            cols.iter().map(|&c| (c, 1_i64)).collect::<Vec<_>>(),
            0_i64,
            problem::objective::HoldRule::exact(),
        )
        .expect("obj");
        Arc::new(model::Model::from_problem(&b.build().expect("prob")).expect("km"))
    }

    fn up(col: usize) -> branch::BranchChoice {
        branch::BranchChoice {
            score: 0.0,
            col,
            primary_side: domain::Side::Lower,
            primary_val: 1,
            alt_side: domain::Side::Upper,
            alt_val: 0,
        }
    }

    fn fix(
        km: &Arc<model::Model>,
        tr: &mut trail::Trail,
        choices: &[branch::BranchChoice],
        prop_cap: u64,
    ) -> Result<Option<Vec<(usize, i64)>>, crate::HeurError> {
        let mut prop = propagation::Propagation::new(Arc::clone(km));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut scope = trail_scope::PropagationScope::new(tr, &mut prop);
        let out = super::fix_batch(
            &super::BatchCtx {
                km,
                st: &structure::Structure::default(),
                level_id: problem::objective::LevelId::new(0),
                primal: &vec![0.5; km.num_cols()],
                prop_cap,
            },
            choices,
            &mut scope,
            &mut clk,
        )?;
        Ok(out.map(|ds| ds.iter().map(|d| (d.col, d.value)).collect()))
    }

    #[test]
    fn fix_batch_skips_columns_fixed_by_earlier_decisions() {
        // x0 = 1 fixes x1 = 0 and x3 = 1 fixes x2 = 0, so neither x1 nor x2 is decided again.
        let km = binary_model(
            4,
            &[
                (&[0, 1], domain::Range::AtMost(1)),
                (&[2, 3], domain::Range::AtMost(1)),
            ],
        );
        let mut tr = trail::Trail::from_model(&km);
        let kept = fix(&km, &mut tr, &[up(0), up(1), up(3), up(2)], 1 << 30).expect("fix");
        assert_eq!(kept, Some(vec![(0, 1), (3, 1)]));
    }

    #[test]
    fn fix_batch_keeps_alternate_side_when_primary_conflicts() {
        // x1 = 1 fixes x0 = 0 and x2 = 0, which x0 + x2 >= 1 forbids.
        let km = binary_model(
            3,
            &[
                (&[0, 1], domain::Range::AtMost(1)),
                (&[0, 2], domain::Range::AtLeast(1)),
                (&[1, 2], domain::Range::AtMost(1)),
            ],
        );
        let mut tr = trail::Trail::from_model(&km);
        let kept = fix(&km, &mut tr, &[up(1)], 1 << 30).expect("fix");
        assert_eq!(kept, Some(vec![(1, 0)]));
    }

    #[test]
    fn fix_batch_rejects_a_column_whose_sides_both_conflict() {
        // x0 = 1 fixes x1 = x2 = 0 against x1 + x2 >= 1; x0 = 0 fixes x3 = x4 = 1 against
        // x3 + x4 <= 1.
        let km = binary_model(
            5,
            &[
                (&[0, 1], domain::Range::AtMost(1)),
                (&[0, 2], domain::Range::AtMost(1)),
                (&[1, 2], domain::Range::AtLeast(1)),
                (&[0, 3], domain::Range::AtLeast(1)),
                (&[0, 4], domain::Range::AtLeast(1)),
                (&[3, 4], domain::Range::AtMost(1)),
            ],
        );
        let mut tr = trail::Trail::from_model(&km);
        assert_eq!(fix(&km, &mut tr, &[up(0)], 1 << 30).expect("fix"), None);
    }

    #[test]
    fn fix_batch_commits_one_decision_when_the_propagation_cap_is_spent() {
        let km = binary_model(3, &[(&[0, 1, 2], domain::Range::AtMost(2))]);
        let mut tr = trail::Trail::from_model(&km);
        let kept = fix(&km, &mut tr, &[up(0), up(1), up(2)], 1).expect("fix");
        assert_eq!(kept, Some(vec![(0, 1)]));
    }

    #[test]
    fn fix_batch_returns_err_on_trail_invariant() {
        let km = binary_model(2, &[(&[0, 1], domain::Range::AtLeast(1))]);
        let short = binary_model(1, &[]);
        let mut tr = trail::Trail::from_model(&short);
        let down = branch::BranchChoice {
            primary_side: domain::Side::Upper,
            primary_val: 0,
            ..up(0)
        };
        let res = fix(&km, &mut tr, &[down], 1 << 30);
        assert!(res.is_err(), "expected a loud invariant error, got {res:?}");
    }

    #[test]
    fn step_cost_prior_never_plans_below_the_floor_and_measurements_replace_it() {
        let mut cost = super::StepCost::from_prior(1_000);
        assert_eq!(cost.affordable_steps(500, 4), 4);
        cost.record(10);
        assert_eq!(cost.affordable_steps(500, 4), 50);
        cost.record(30);
        assert_eq!(cost.affordable_steps(500, 4), 25);
        assert_eq!(cost.affordable_steps(0, 4), 1);
    }

    #[test]
    fn flipped_choice_is_settled() {
        let choice = up(0);
        assert!(!choice.is_settled_by(&[]));
        assert!(choice.flipped().is_settled_by(&[]));
        let took_alternate = super::BatchDecision {
            col: 0,
            side: domain::Side::Upper,
            value: 0,
            prev_x: 0.5,
        };
        assert!(choice.is_settled_by(&[took_alternate]));
    }
}
