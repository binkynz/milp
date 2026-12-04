//! Multi-level exact recession-ray certification and zero-objective feasibility twin verification.
//!
//! # References
//!
//! - R. R. Meyer (1974). On the existence of optimal solutions to integer and mixed-integer
//!   programming problems. Mathematical Programming 7(1):223-235.

use std::rc::Rc;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;

use milp_core::control::{job, memory, net, work};
use milp_core::invariant;
use milp_core::model::{column, level, objective, problem, row, tie, value};
use milp_core::space::{acceptor, hold};
use milp_search::formation::{self, pipeline};
use milp_search::ledger::kept;
use milp_search::lex::{self, component, record, session, split, watch};
use milp_search::member;
use milp_search::portfolio::{self, method};
use milp_search::tree::settings as search_settings;
use milp_search::{settings, state, unbounded};
use milp_simplex::row as engine_row;

use crate::engine::{lazy, observer, oracle, settings as map_settings};
use crate::{model, solve};

pub(crate) struct LevelTarget<'a> {
    pub(crate) problem: &'a Arc<problem::MipProblem>,
    pub(crate) active_level: level::Id,
    pub(crate) held: &'a [hold::Hold],
}

pub(crate) struct TwinLimits<'a> {
    pub(crate) budget: work::Units,
    pub(crate) limit: work::Limit,
    pub(crate) tree_memory: memory::Bytes,
    pub(crate) net: net::SafetyNet,
    pub(crate) fault: &'a lazy::LazyFault,
}

pub(crate) struct UnboundedCheck {
    pub(crate) ray: solve::Ray,
    pub(crate) witness: Option<oracle::Witness>,
    pub(crate) extra_work: u64,
    pub(crate) extra_nodes: u64,
    pub(crate) extra_undecided: u64,
}

pub(crate) struct ConfirmedUnbounded {
    pub(crate) level: model::LevelId,
    pub(crate) check: UnboundedCheck,
}

pub(crate) struct ResolveContext<'a> {
    pub(crate) problem: &'a Arc<problem::MipProblem>,
    pub(crate) held: &'a [hold::Hold],
    pub(crate) records: &'a [record::Record],
    pub(crate) level_count: usize,
    pub(crate) undecided: u64,
}

pub(crate) struct Checker;

impl Checker {
    pub(crate) fn resolve(
        ctx: &ResolveContext<'_>,
        early_ray: Option<observer::EarlyRay>,
        existing_witness: Option<&oracle::Witness>,
        limits: &TwinLimits<'_>,
    ) -> Result<Option<ConfirmedUnbounded>, solve::SolveError> {
        let map_err = |err: invariant::Error| {
            if let Some(reason) = limits.fault.reason() {
                return solve::SolveError::InvalidLazyCut { reason };
            }
            solve::SolveError::Invariant(solve::InvariantError::new(err))
        };
        if let Some(early) = early_ray {
            let lvl_id = early.level.to_internal();
            let earlier_held: Vec<hold::Hold> = ctx
                .held
                .iter()
                .copied()
                .filter(|h| h.level() < lvl_id)
                .collect();
            let target = LevelTarget {
                problem: ctx.problem,
                active_level: lvl_id,
                held: &earlier_held,
            };
            let check =
                Self::confirm_ray(&target, early.ray, existing_witness, limits).map_err(map_err)?;

            return Ok(Some(ConfirmedUnbounded {
                level: early.level,
                check,
            }));
        }
        if ctx.undecided != 0 || limits.net.fired() {
            return Ok(None);
        }
        let Some(open_level) =
            map_settings::first_unbounded_candidate(ctx.records, ctx.level_count)
        else {
            return Ok(None);
        };
        let lvl_id = open_level.to_internal();
        let earlier_held: Vec<hold::Hold> = ctx
            .held
            .iter()
            .copied()
            .filter(|h| h.level() < lvl_id)
            .collect();
        let target = LevelTarget {
            problem: ctx.problem,
            active_level: lvl_id,
            held: &earlier_held,
        };
        let holds_lowering = member::Holds::new(Arc::clone(ctx.problem));
        let checked =
            Self::check(&target, existing_witness, &holds_lowering, limits).map_err(map_err)?;

        Ok(checked.map(|check| ConfirmedUnbounded {
            level: open_level,
            check,
        }))
    }

    pub(crate) fn find_ray(
        problem: &problem::MipProblem,
        active_level: level::Id,
        held: &[hold::Hold],
        lowering_ref: &dyn hold::HoldLowering,
    ) -> Option<solve::Ray> {
        if problem.boxed() {
            return None;
        }
        let held_values: Vec<value::Value> = held
            .iter()
            .filter(|h| h.level() < active_level)
            .map(hold::Hold::limit)
            .collect();
        if held_values.len() != active_level.slot() {
            return None;
        }
        let finder = unbounded::Unbounded::new(problem, search_settings::Settings::default());
        let families = problem.families().listed();
        let raw_ray = match finder.run(active_level, &held_values, Some(lowering_ref), &families) {
            Ok(unbounded::Outcome::Ray(raw_ray)) => raw_ray,
            Ok(_) | Err(_) => return None,
        };
        // Defense in depth: verify every lazy family's owned columns are unlocked along the ray.
        for family in problem.families().iter() {
            for &col in family.owned() {
                let entry = raw_ray
                    .entries()
                    .binary_search_by_key(&col, |&(c, _)| c)
                    .ok()
                    .and_then(|at| raw_ray.entries().get(at))
                    .map_or(0, |&(_, e)| e);
                if entry == 0 {
                    continue;
                }
                let free = family.locks(col).is_some_and(|locks| match entry > 0 {
                    true => locks.up() == 0,
                    false => locks.down() == 0,
                });
                if !free {
                    return None;
                }
            }
        }
        let entries: Vec<(model::Var, i128)> = raw_ray
            .entries()
            .iter()
            .map(|&(id, entry)| (model::Var::from_column(id), entry))
            .collect();

        Some(solve::Ray::new(
            model::LevelId::from_slot(active_level.get()),
            entries,
        ))
    }

    pub(crate) fn confirm_ray(
        target: &LevelTarget<'_>,
        ray: solve::Ray,
        existing_witness: Option<&oracle::Witness>,
        limits: &TwinLimits<'_>,
    ) -> Result<UnboundedCheck, invariant::Error> {
        if existing_witness.is_some() || limits.net.fired() || limits.fault.tripped() {
            return Ok(UnboundedCheck {
                ray,
                witness: None,
                extra_work: 0,
                extra_nodes: 0,
                extra_undecided: 0,
            });
        }

        let earlier_held: Vec<hold::Hold> = target
            .held
            .iter()
            .copied()
            .filter(|h| h.level() < target.active_level)
            .collect();
        let Some(built_twin) = build_twin(target.problem, target.active_level, &earlier_held)
        else {
            return Ok(UnboundedCheck {
                ray,
                witness: None,
                extra_work: 0,
                extra_nodes: 0,
                extra_undecided: 0,
            });
        };
        let twin = Arc::new(built_twin.problem);
        let twin_job = job::Job::new(limits.limit, Some(limits.tree_memory));
        let twin_undecided = oracle::Undecided::default();
        let twin_context = oracle::ActiveContext::new(level::Id::new(0));
        let lowering_emitted = Arc::new(oracle::Lowered::new(Arc::clone(&twin)));
        let built = Arc::clone(&lowering_emitted);
        let lower_fn: formation::Lower<'static, oracle::Lowered> =
            Rc::new(move || Ok(Arc::clone(&built)));
        let staged =
            formation::Stage::within(lowering_emitted, acceptor::Acceptance::Refusing, None, None);
        let (p_clone, ctx_clone, und_clone, fault_clone) = (
            Arc::clone(&twin),
            twin_context,
            twin_undecided.clone(),
            limits.fault.clone(),
        );
        let factory_fn: formation::Factory<'static, oracle::Lowered, oracle::Accepting> =
            Rc::new(move |_, shared_holds| {
                Ok(oracle::Accepting::new(
                    oracle::Oracle::new(
                        Arc::clone(&p_clone),
                        ctx_clone.clone(),
                        und_clone.clone(),
                        fault_clone.clone(),
                    ),
                    shared_holds,
                ))
            });
        let twin_settings = settings::Settings::default();
        let formations = pipeline::Pipeline::new(
            lower_fn,
            &staged,
            twin_settings.presolve,
            factory_fn,
            (None, None),
        );
        let first = level::Id::new(0);
        let mut shared = state::MipState::new(
            kept::Kept::new(oracle::Ranker, first),
            level::View::new(first, level::Position::Last),
            method::Kind::BranchAndBound,
        );
        shared.lend(twin_job.clone());
        let weight = u64::try_from(twin.columns().len())
            .unwrap_or(u64::MAX)
            .max(1);
        let case =
            formations
                .portfolio(Vec::new())
                .case(shared, weight, &twin_settings, limits.net);
        let mut components: Vec<
            component::Component<'static, formation::Layered<oracle::Accepting>, oracle::Ranker>,
        > = vec![component::Component::new(case)];
        let level_plans = [lex::LevelPlan::new(
            split::Split::whole(),
            first,
            level::Position::Last,
            Vec::new(),
            oracle::LevelLabel(model::LevelId::from_slot(0)),
        )];
        let rules = oracle::Rules::new(Arc::clone(&twin));
        let _ = session::Session::new(
            &rules,
            &level_plans,
            session::SessionConfig {
                budget: limits.budget,
                remaining: limits.budget,
                slice: twin_settings.slice,
                schedule: twin_settings.schedule,
                ties: twin_settings.ties.allowance(),
            },
            limits.net,
            &twin_job,
        )
        .run(&mut components, None::<&mut TwinQuiet>)?;

        let found_witness = components
            .first()
            .and_then(component::Component::incumbent)
            .map(|inc| inc.witness().clone());
        let extra_nodes = components.first().map_or(0, |c| {
            c.case().shared().domain().ledger().counters().nodes()
        });
        let extra_work = twin_job.measured().get();
        let extra_undecided = twin_undecided.get();

        // Evaluate the exact feasible point against the original problem's objectives directly
        // without re-solving an unbounded continuous subproblem, and verify every earlier hold
        // in exact BigRational arithmetic when a relaxed ceil() row had to be used.
        let recomputed = found_witness.and_then(|w| {
            let orig_oracle = oracle::Oracle::new(
                Arc::clone(target.problem),
                oracle::ActiveContext::new(target.active_level),
                oracle::Undecided::default(),
                limits.fault.clone(),
            );
            let exact_levels = orig_oracle.evaluate_levels(w.values())?;
            if built_twin.encoding == HoldEncoding::RelaxedFallback {
                for h in &earlier_held {
                    let level_val = exact_levels.get(h.level().slot())?;
                    let limit_rat = BigRational::new(
                        BigInt::from(h.limit().numerator()),
                        BigInt::from(h.limit().denominator()),
                    );
                    if level_val > &limit_rat {
                        return None;
                    }
                }
            }
            let ties = orig_oracle.compute_ties(w.point()).unwrap_or_default();
            Some(oracle::Witness::from_exact(
                w.point().clone(),
                w.exact_point().clone(),
                exact_levels,
                ties,
            ))
        });

        Ok(UnboundedCheck {
            ray,
            witness: recomputed,
            extra_work,
            extra_nodes,
            extra_undecided,
        })
    }

    pub(crate) fn check(
        target: &LevelTarget<'_>,
        existing_witness: Option<&oracle::Witness>,
        lowering_ref: &dyn hold::HoldLowering,
        limits: &TwinLimits<'_>,
    ) -> Result<Option<UnboundedCheck>, invariant::Error> {
        if target.problem.boxed() || limits.net.fired() || limits.fault.tripped() {
            return Ok(None);
        }
        let Some(ray) = Self::find_ray(
            target.problem,
            target.active_level,
            target.held,
            lowering_ref,
        ) else {
            return Ok(None);
        };

        Self::confirm_ray(target, ray, existing_witness, limits).map(Some)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HoldEncoding {
    Exact,
    RelaxedFallback,
}

struct FeasibilityTwin {
    problem: problem::MipProblem,
    encoding: HoldEncoding,
}

struct TwinQuiet;

fn build_twin(
    problem: &problem::MipProblem,
    active_level: level::Id,
    held: &[hold::Hold],
) -> Option<FeasibilityTwin> {
    let mut all_rows: Vec<row::Row> = problem.rows().iter().map(|(_, r)| r.clone()).collect();
    let mut encoding = HoldEncoding::Exact;
    for h in held.iter().filter(|h| h.level() < active_level) {
        let listed = problem.objectives().level(h.level())?;
        let obj = problem.objectives().objective(listed.objective())?;
        if obj.terms().is_empty() {
            let offset_val = value::Value::from(listed.offset());
            if offset_val > h.limit() {
                return None;
            }
            continue;
        }
        let denom = h.limit().denominator();
        if denom == 1 {
            let rhs = h.limit().numerator().checked_sub(listed.offset())?;
            let rhs_i64 = i64::try_from(rhs).ok()?;
            all_rows.push(row::Row::new(
                obj.terms().to_vec(),
                engine_row::Range::AtMost(rhs_i64),
                row::Origin::Model(row::Tag::new(h.level().get())),
            ));
        } else {
            let scaled_terms: Option<Vec<(column::Id, i64)>> = obj
                .terms()
                .iter()
                .map(|&(c, a)| {
                    let prod = i128::from(a).checked_mul(denom)?;
                    Some((c, i64::try_from(prod).ok()?))
                })
                .collect();
            let scaled_rhs = listed
                .offset()
                .checked_mul(denom)
                .and_then(|off| h.limit().numerator().checked_sub(off))
                .and_then(|r| i64::try_from(r).ok());
            if let (Some(terms), Some(rhs_i64)) = (scaled_terms, scaled_rhs) {
                all_rows.push(row::Row::new(
                    terms,
                    engine_row::Range::AtMost(rhs_i64),
                    row::Origin::Model(row::Tag::new(h.level().get())),
                ));
            } else {
                let rhs = h.limit().ceil().checked_sub(listed.offset())?;
                let rhs_i64 = i64::try_from(rhs).ok()?;
                all_rows.push(row::Row::new(
                    obj.terms().to_vec(),
                    engine_row::Range::AtMost(rhs_i64),
                    row::Origin::Model(row::Tag::new(h.level().get())),
                ));
                encoding = HoldEncoding::RelaxedFallback;
            }
        }
    }
    let zero_obj = objective::Objective::new(Vec::new());
    let zero_level = level::Level::new(
        objective::Id::new(0),
        0,
        Some(1),
        level::Rule::Exact,
        None,
        level::Position::Last,
    );
    let twin = problem::MipProblem::new(
        problem.columns().clone(),
        row::Rows::new(all_rows),
        problem.indicators().clone(),
        objective::Objectives::new(vec![zero_obj], vec![zero_level]),
        tie::Order::default(),
        problem.priorities().clone(),
        problem.annotations().clone(),
    );

    twin.with_families(problem.families().clone())
        .ok()
        .map(|problem| FeasibilityTwin { problem, encoding })
}

impl<C> watch::Watch<C> for TwinQuiet {
    fn start(&mut self, _index: usize, _components: &[C]) {}
    fn running(&mut self, _index: usize) {}
    fn ran(&mut self, _index: usize, _component: &C) {}
    fn end(&mut self, _components: &[C]) {}
}

impl lex::Observer<oracle::Ranker> for TwinQuiet {
    fn slice(
        &mut self,
        _state: &state::MipState<kept::Kept<oracle::Ranker>>,
        _given: portfolio::Given<method::Kind>,
    ) {
    }
    fn given(&mut self, _given: portfolio::Given<method::Kind>) {}
}
