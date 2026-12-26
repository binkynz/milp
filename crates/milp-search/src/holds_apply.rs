//! Exact lexicographic hold lowering, optimal-face fixing extraction, attached-level-row
//! elision, GCD fractional hold scaling, and bounded activity propagation sweeps.

use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_presolve::postsolve;

mod face_fixings;
mod lower_hold;
mod sweep;

use crate as search;
use crate::branch::reduced_costs;

/// Whether settled holds and face fixings could be installed on a working formulation.
///
/// Ordered by precedence: a proof of infeasibility outranks a hold no row can express.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[must_use]
pub(crate) enum HoldStatus {
    /// Every hold and fixing is installed exactly.
    Consistent,
    /// Some hold's exact row passes the core side or coefficient limit; nothing was installed.
    Unrepresentable,
    /// Holds and fixings proved the formulation infeasible.
    Infeasible,
}

impl HoldStatus {
    const fn from_consistent(consistent: bool) -> Self {
        if consistent {
            Self::Consistent
        } else {
            Self::Infeasible
        }
    }
}

/// Outcome of lowering lexicographic holds and optimal-face domain fixings onto a formulation.
#[derive(Clone, Debug)]
pub(crate) enum HoldApplyOutcome {
    /// Holds and domain fixings applied consistently, yielding an updated formulation.
    Applied(Box<problem::Problem>),
    /// Applied holds and fixings proved the formulation infeasible by domain or activity check.
    Infeasible,
    /// A hold's exact row passes the core side or coefficient limit.
    Unrepresentable,
}

/// Inputs required to extract sound domain fixings valid across the settled optimal face of a level.
pub(crate) struct FaceExtractionInput<'a> {
    pub(crate) problem: &'a problem::Problem,
    pub(crate) active_level: problem::objective::LevelId,
    pub(crate) exact_hold_satisfied: bool,
    pub(crate) postsolve: Option<&'a postsolve::Postsolve>,
    pub(crate) safe_rc: Option<&'a reduced_costs::SafeReducedCostTable>,
    pub(crate) incumbent: &'a number::Rational,
}

/// Extracts exact `(column, side, value)` domain fixings in `input.problem` coordinates valid
/// for every feasible point satisfying settled holds and optimality of `input.active_level`.
#[must_use]
pub(crate) fn extract_optimal_face_fixings(
    input: FaceExtractionInput<'_>,
) -> Vec<(problem::column::Id, domain::Side, i64)> {
    let mut raw = Vec::new();

    if let Some(ps) = input.postsolve {
        face_fixings::collect_presolve_face_fixings(ps, &mut raw);
    }

    if input.exact_hold_satisfied {
        if let Some(rc_table) = input.safe_rc {
            for (red_col, side, val) in rc_table.exact_optimal_face_fixings(input.incumbent) {
                face_fixings::map_reduced_fixing_to_parent(
                    input.problem,
                    input.postsolve,
                    red_col.into(),
                    side,
                    val,
                    &mut raw,
                );
            }
        }
        face_fixings::collect_zero_row_face_fixings(input.problem, input.active_level, &mut raw);
    }

    face_fixings::canonicalize_face_fixings(input.problem, raw)
}

/// Lowers `holds` and `face_fixings` onto `source`, eliding attached or redundant level rows,
/// scaling fractional continuous holds via exact GCD multipliers, and running a deterministic
/// kernel activity propagation sweep.
pub(crate) fn apply_exact_holds_and_face_fixings(
    source: &problem::Problem,
    holds: &[(problem::objective::LevelId, number::Rational)],
    face_fixings: &[(problem::column::Id, domain::Side, i64)],
    active_level: problem::objective::LevelId,
    clock: &mut clock::DetClock,
) -> Result<HoldApplyOutcome, search::SearchError> {
    let mut cols: Vec<problem::column::Column> = source.columns().iter().map(|(_, c)| *c).collect();
    if !face_fixings::apply_fixings_to_columns(&mut cols, face_fixings)? {
        return Ok(HoldApplyOutcome::Infeasible);
    }

    if holds.is_empty() && face_fixings.is_empty() {
        return Ok(HoldApplyOutcome::Applied(Box::new(source.clone())));
    }

    let mut constraints: Vec<Option<problem::constraint::Constraint>> = source
        .constraints()
        .iter()
        .map(|(_, c)| Some(c.clone()))
        .collect();

    for &(lvl_id, ref limit) in holds {
        match lower_hold::lower_single_hold(source, &mut cols, &mut constraints, lvl_id, limit)? {
            HoldStatus::Consistent => {}
            HoldStatus::Infeasible => return Ok(HoldApplyOutcome::Infeasible),
            HoldStatus::Unrepresentable => return Ok(HoldApplyOutcome::Unrepresentable),
        }
    }

    let mut tentative = sweep::rebuild_problem(source, cols, constraints, None)?;
    match sweep::run_activity_sweep(&tentative, active_level, clock)? {
        sweep::SweepOutcome::Infeasible => return Ok(HoldApplyOutcome::Infeasible),
        sweep::SweepOutcome::Tightened(next_cols) => {
            let mut next_constraints: Vec<Option<problem::constraint::Constraint>> = tentative
                .constraints()
                .iter()
                .map(|(_, c)| Some(c.clone()))
                .collect();
            let mut clean_cols = next_cols;
            if !sweep::re_elide_level_rows(&mut clean_cols, &mut next_constraints)? {
                return Ok(HoldApplyOutcome::Infeasible);
            }
            tentative = sweep::rebuild_problem(
                &tentative,
                clean_cols,
                next_constraints,
                Some(tentative.constraints().len()),
            )?;
        }
    }

    Ok(HoldApplyOutcome::Applied(Box::new(tentative)))
}

#[cfg(test)]
mod tests {

    use milp_core::problem::{self, builder, objective};
    use milp_core::{clock, domain};
    use milp_exact::number;

    #[test]
    fn scales_fractional_continuous_hold_with_exact_gcd() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_continuous(0, 10).unwrap();
        let x1 = mb.add_continuous(0, 10).unwrap();
        let obj = mb.objective(vec![(x0, 3), (x1, 6)]).unwrap();
        let _ = mb
            .level(objective::Level::new(
                obj,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Earlier,
            ))
            .unwrap();
        let tail = mb.objective(vec![(x0, 1)]).unwrap();
        let _ = mb
            .level(objective::Level::new(
                tail,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Last,
            ))
            .unwrap();
        let prob = mb.build().unwrap();

        let lim = number::Rational::from_big(num_rational::BigRational::new(
            num_bigint::BigInt::from(3_i64),
            num_bigint::BigInt::from(2_i64),
        ));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = super::apply_exact_holds_and_face_fixings(
            &prob,
            &[(objective::LevelId::new(0), lim)],
            &[],
            objective::LevelId::new(1),
            &mut clk,
        )
        .expect("hold lowering succeeds");

        let super::HoldApplyOutcome::Applied(updated) = out else {
            panic!("expected consistent fractional hold");
        };
        let level_con = updated
            .constraints()
            .iter()
            .find(|(_, c)| {
                c.origin() == problem::constraint::Origin::Level(objective::LevelId::new(0))
            })
            .expect("expected exact scaled level row")
            .1;
        let lin = level_con.as_linear().expect("linear hold row");
        assert_eq!(lin.terms(), &[(x0, 2), (x1, 4)]);
        assert_eq!(lin.range(), domain::Range::AtMost(1));
    }

    // A hold whose reduced side passes the row-side limit is reported unrepresentable, for
    // continuous and integer terms alike, instead of building a row the problem cannot hold; at
    // the limit it is kept.
    #[test]
    fn reports_a_hold_past_the_row_side_limit_as_unrepresentable() {
        let limit = i128::from(domain::Bounds::LIMIT);
        let continuous = problem::column::Integrality::Continuous;
        let integer = problem::column::Integrality::Integer;
        for (kind, numerator, kept) in [
            (continuous, limit, true),
            (continuous, 3 * limit, true),
            (continuous, 3 * (limit + 1), false),
            (continuous, limit << 8, false),
            (integer, 6 * limit, true),
            (integer, 6 * (limit + 1), false),
        ] {
            let mut mb = builder::Builder::new();
            let mut add = || match kind {
                problem::column::Integrality::Integer => mb.add_integer(0, domain::Bounds::LIMIT),
                _ => mb.add_continuous(0, domain::Bounds::LIMIT),
            };
            let x0 = add().unwrap();
            let x1 = add().unwrap();
            let obj = mb.objective(vec![(x0, 3), (x1, 6)]).unwrap();
            let _ = mb
                .level(objective::Level::new(
                    obj,
                    0,
                    None,
                    objective::HoldRule::exact(),
                    None,
                    objective::Position::Earlier,
                ))
                .unwrap();
            let tail = mb.objective(vec![(x0, 1)]).unwrap();
            let _ = mb
                .level(objective::Level::new(
                    tail,
                    0,
                    None,
                    objective::HoldRule::exact(),
                    None,
                    objective::Position::Last,
                ))
                .unwrap();
            let prob = mb.build().unwrap();
            let lim = number::Rational::from_big(num_rational::BigRational::new(
                num_bigint::BigInt::from(numerator),
                num_bigint::BigInt::from(2_i64),
            ));
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

            let out = super::apply_exact_holds_and_face_fixings(
                &prob,
                &[(objective::LevelId::new(0), lim)],
                &[],
                objective::LevelId::new(1),
                &mut clk,
            )
            .expect("hold lowering succeeds");

            let applied = matches!(out, super::HoldApplyOutcome::Applied(_));
            let refused = matches!(out, super::HoldApplyOutcome::Unrepresentable);
            assert_eq!((applied, refused), (kept, !kept), "{kind:?} {numerator}");
        }
    }

    #[test]
    fn elides_attached_level_row_instead_of_adding_duplicate() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let link = mb
            .add_linear_domain(
                vec![(x0, 2), (x1, 4)],
                domain::Range::between(0, 10).unwrap(),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .unwrap();
        let obj = mb.objective(vec![(x0, 1), (x1, 2)]).unwrap();
        let _ = mb
            .level(objective::Level::new(
                obj,
                0,
                None,
                objective::HoldRule::exact(),
                Some(link),
                objective::Position::Earlier,
            ))
            .unwrap();
        let tail = mb.objective(vec![(x0, 1)]).unwrap();
        let _ = mb
            .level(objective::Level::new(
                tail,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Last,
            ))
            .unwrap();
        let prob = mb.build().unwrap();

        let lim = number::Rational::from(2_i64);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out = super::apply_exact_holds_and_face_fixings(
            &prob,
            &[(objective::LevelId::new(0), lim)],
            &[],
            objective::LevelId::new(1),
            &mut clk,
        )
        .expect("hold lowering succeeds");

        let super::HoldApplyOutcome::Applied(updated) = out else {
            panic!("expected consistent elided hold");
        };
        assert_eq!(updated.constraints().len(), 1);
        let lin = updated
            .constraints()
            .get(link)
            .and_then(problem::constraint::Constraint::as_linear)
            .expect("attached row remains linear");
        assert_eq!(lin.range(), domain::Range::between(0, 4).unwrap());
    }
}
