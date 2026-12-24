//! Exact bound and Farkas-ray evaluation methods for [`super::Evaluated`].

use std::cmp::Ordering;

use milp_core::index::{self, Key as _};
use milp_exact::value;

use crate::bound::{self, correction, effort, evaluation, listing, multiplier};
use crate::cert as certificate;
use crate::model::{self, column, row};
use crate::sparse::scattered;
use crate::{scale, session, slot, state};

// What a ray's multipliers are rounded to: a power-of-two grid, or whole numbers.
#[derive(Clone, Copy)]
enum RayGrid {
    Dyadic,
    Whole,
}

impl super::Evaluated {
    pub(crate) fn new(rows: u32, columns: u32) -> super::Evaluated {
        super::Evaluated {
            multipliers: multiplier::Multipliers::new(rows),
            evaluation: evaluation::Evaluation::new(rows, columns),
            reading: None,
        }
    }

    pub(crate) fn bound(&self) -> Option<value::Value> {
        self.reading.and_then(evaluation::Reading::value)
    }

    pub(crate) fn reading(&self) -> Option<evaluation::Reading> {
        self.reading
    }

    // What the last bound's correction did, held or refused; nothing for a bound or certificate
    // that ran none.
    pub(crate) fn effort(&self) -> effort::Effort {
        self.evaluation.effort()
    }

    // The exact evaluation behind the last reading, its multipliers and reduced costs over 2^E.
    pub(crate) fn evaluation(&self) -> &evaluation::Evaluation {
        &self.evaluation
    }

    // The rounded multipliers behind an uncorrected bound; a corrected one rests on other
    // multipliers, which `correction` hands out.
    pub(crate) fn listed(&self) -> Option<&[(row::Id, bound::Multiplier)]> {
        self.uncorrected().then(|| self.multipliers.listed())
    }

    // The certificate of an uncorrected bound over the active objective, copied out of the scratch.
    pub(super) fn dual_bound(
        &self,
        state: &state::State,
        binding: certificate::Binding,
    ) -> Option<certificate::DualBound> {
        Some(certificate::DualBound::new(
            self.listed()?.to_vec(),
            state.costs().objective(),
            bound::Safe::new(self.bound()?, binding),
        ))
    }

    // An uncorrected bound's exact reduced costs; a corrected bound's are not kept.
    pub(crate) fn reduced(&self, var: slot::Var) -> Option<value::Value> {
        if !self.uncorrected() {
            return None;
        }
        self.evaluation.reduced(var)
    }

    pub(crate) fn correction(&self) -> Option<&correction::Correction> {
        match self.reading {
            Some(evaluation::Reading::Corrected(_)) => self.evaluation.correction(),
            _ => None,
        }
    }

    // The wide pass's multipliers behind a corrected bound whose multipliers leave 384 bits, or
    // whose value was floored, the list then proving the exact value above the floored bound.
    pub(crate) fn widened(&self) -> Option<&listing::Widened> {
        match self.reading {
            Some(evaluation::Reading::Corrected(_)) => self.evaluation.widened(),
            _ => None,
        }
    }

    // The bound from the current y under the true costs, whatever the working costs were: weak
    // duality holds for any multipliers, so a perturbed or unfinished y only weakens it. No
    // value when the exact sum leaves its range or a reduced cost picks a steering side. A
    // deactivated row's dual is left out: its box is implied by the column boxes, so dropping it
    // can only raise the bound.
    pub(crate) fn evaluate(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<evaluation::Reading, session::InvariantError> {
        self.evaluate_with(model, scaling, state, evaluation::CorrectionPolicy::Allow)
    }

    pub(crate) fn evaluate_with(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        correction: evaluation::CorrectionPolicy,
    ) -> Result<evaluation::Reading, session::InvariantError> {
        self.evaluate_with_budget(model, scaling, state, correction, None)
    }

    pub(crate) fn evaluate_with_budget(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        correction: evaluation::CorrectionPolicy,
        budget: Option<effort::Budget>,
    ) -> Result<evaluation::Reading, session::InvariantError> {
        let objective = crate::bound::active_objective(model, state)?;

        self.evaluate_at_with_budget(
            (model, scaling),
            (
                state.costs().exponent(),
                state
                    .rows()
                    .zeroed(state.price().y().values().iter().copied()),
            ),
            (state.domain().boxes(), state.rows()),
            objective,
            (correction, budget),
        )
    }

    // `evaluate`'s steps over y already zeroed on the deactivated rows, scaled by 2^-exponent
    // as the active objective is, and over boxes given apart from the engine's: a deferred
    // bound's comes out bit for bit as the eager one it stands in for, its correction included,
    // which reads nothing else.
    pub(crate) fn evaluate_at(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        (exponent, duals): (i32, impl Iterator<Item = f64> + Clone),
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        objective: &[(slot::Var, i64)],
    ) -> Result<evaluation::Reading, session::InvariantError> {
        self.evaluate_at_with_budget(
            (model, scaling),
            (exponent, duals),
            (boxes, rows),
            objective,
            (evaluation::CorrectionPolicy::Allow, None),
        )
    }

    fn evaluate_at_with_budget(
        &mut self,
        (model, scaling): (&model::Model, &scale::Scaling),
        (exponent, duals): (i32, impl Iterator<Item = f64> + Clone),
        (boxes, rows): (&index::Vec<slot::Var, column::Bounds>, &state::domain::Rows),
        objective: &[(slot::Var, i64)],
        (correction, budget): (evaluation::CorrectionPolicy, Option<effort::Budget>),
    ) -> Result<evaluation::Reading, session::InvariantError> {
        self.reading = None;
        self.multipliers.round(scaling, exponent, duals)?;
        self.multipliers.clamp(model)?;

        let reading = match correction {
            evaluation::CorrectionPolicy::Repair => self.evaluation.evaluate_bound_repaired(
                &mut self.multipliers,
                model,
                (boxes, rows),
                objective,
                budget,
            )?,
            evaluation::CorrectionPolicy::Allow | evaluation::CorrectionPolicy::Skip => {
                self.evaluation.evaluate_bound_with_budget(
                    &self.multipliers,
                    model,
                    (boxes, rows),
                    objective,
                    correction,
                    budget,
                )
            }
        };
        self.evaluation.effort().sound()?;
        self.reading = Some(reading);
        Ok(reading)
    }

    // The candidate ray direction · ρ_r proves the rows infeasible over the current boxes when
    // Σ_i min(V_i L_i, V_i U_i) − Σ_j max(g_j l_j, g_j u_j) > 0 with g = Aᵀ V exactly, which is
    // the bound's evaluation with a zero objective. Either sign of the ray may be the proof.
    // A deactivated row is left out of the ray. Returns the margin, if one sign proved it, with
    // its multipliers in `ray`, and how many evaluations overflowed.
    pub(super) fn certify(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        rho: &scattered::Scattered<slot::Row>,
        direction: f64,
    ) -> Result<(Option<value::Value>, u64), session::InvariantError> {
        self.reading = None;
        let ray = (0..model.rows())
            .map(|row| direction * rho.value(slot::Row::from_slot(row)).unwrap_or(0.0));
        let ray = state.rows().zeroed(ray);

        let mut overflows = 0;
        for grid in [RayGrid::Dyadic, RayGrid::Whole] {
            let mut unbounded = false;
            for negated in [false, true] {
                // The first sign's clamp zeroed entries the other sign may use, so a model with
                // a steering side rounds the ray again before negating it.
                if !negated || model.steered() {
                    let rounded = match grid {
                        RayGrid::Dyadic => self.multipliers.round_ray(scaling, ray.clone())?,
                        RayGrid::Whole => self.multipliers.round_ray_whole(scaling, ray.clone())?,
                    };
                    if !rounded {
                        return Ok((None, overflows));
                    }
                }
                if negated {
                    self.multipliers.negate()?;
                }
                self.multipliers.clamp(model)?;

                let margin =
                    self.evaluation
                        .evaluate(&self.multipliers, model, state.domain().boxes(), &[]);
                match margin {
                    evaluation::Reading::Value(margin) => {
                        if margin.sign() == Ordering::Greater {
                            return Ok((Some(margin), overflows));
                        }
                    }
                    evaluation::Reading::Overflow => overflows += 1,
                    evaluation::Reading::Unbounded => unbounded = true,
                    // A certificate is never corrected, so these two do not arise here.
                    evaluation::Reading::Corrected(_) | evaluation::Reading::Refused => {}
                }
            }
            // Only a column with a steering side needs the ray to cancel exactly.
            if !unbounded {
                break;
            }
        }
        Ok((None, overflows))
    }

    // The bound from caller-supplied duals, already in the scaled units of the active objective;
    // what its correction did stays behind it in `effort`.
    pub(super) fn evaluate_duals(
        &mut self,
        model: &model::Model,
        scaling: &scale::Scaling,
        state: &state::State,
        duals: impl Iterator<Item = f64> + Clone,
    ) -> Option<(value::Value, Option<correction::Correction>)> {
        self.multipliers
            .round(
                scaling,
                state.costs().exponent(),
                state.rows().zeroed(duals),
            )
            .ok()?;
        self.multipliers.clamp(model).ok()?;
        let objective = crate::bound::active_objective(model, state).ok()?;

        let value = self
            .evaluation
            .evaluate_bound(
                &self.multipliers,
                model,
                (state.domain().boxes(), state.rows()),
                objective,
            )
            .value()?;
        Some((value, self.evaluation.correction().cloned()))
    }

    // The multipliers of the ray `certify` last proved infeasible.
    pub(super) fn ray(&self) -> &[(row::Id, bound::Multiplier)] {
        self.multipliers.listed()
    }

    fn uncorrected(&self) -> bool {
        matches!(self.reading, Some(evaluation::Reading::Value(_)))
    }
}
