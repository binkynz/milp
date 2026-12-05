//! Translation between public `milp::options` and calibrated `milp_search::settings`, plus
//! exact outcome assembly from lexicographic session records.

use milp_core::control::{job, memory, stop, work};
use milp_core::cut::{self, families as cut_families};
use milp_core::model::{column, problem};
use milp_core::presolve::settings as presolve_settings;
use milp_core::space::acceptor;
use milp_search::lex::{self, record};
use milp_search::portfolio;
use milp_search::settings;

use crate::engine::oracle;
use crate::{certificate, exact, model, options, solve};

pub(crate) struct ResolvedBudget {
    pub(crate) planned: work::Units,
    pub(crate) limit: work::Limit,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SessionStatus {
    pub(crate) infeasible_at: Option<model::LevelId>,
    pub(crate) stopped_at: Option<model::LevelId>,
    pub(crate) unbounded_level: Option<model::LevelId>,
    pub(crate) undecided: u64,
}

pub(crate) struct SessionSummary<'a> {
    pub(crate) records: &'a [record::Record],
    pub(crate) ended_reason: Option<portfolio::Ended>,
    pub(crate) infeasible_at: Option<model::LevelId>,
    pub(crate) stopped_at: Option<model::LevelId>,
    pub(crate) opened_levels: usize,
}

pub(crate) struct OutcomeAssembly<'a> {
    pub(crate) summary: &'a SessionSummary<'a>,
    pub(crate) witness: Option<&'a oracle::Witness>,
    pub(crate) ray: Option<solve::Ray>,
    pub(crate) unbounded_level: Option<model::LevelId>,
    pub(crate) root_bound: Option<f64>,
    pub(crate) stats: solve::Stats,
    pub(crate) certificate: Option<certificate::Certificate>,
}

pub(crate) fn apply_overrides(mdl: &model::Model, opts: &options::Options) -> options::Options {
    let mut effective = opts.clone();
    if mdl.num_levels() == 1
        && let Some(ov) = opts.level_overrides.get(&model::LevelId::from_slot(0))
    {
        if let Some(b) = ov.budget {
            effective.budget = b;
        }
        if let Some(p) = ov.presolve {
            effective.presolve = p;
        }
        if let Some(c) = ov.cuts {
            effective.cuts = c;
        }
        if let Some(h) = ov.heuristics {
            effective.heuristics = h;
        }
    }

    effective
}

pub(crate) fn build_settings(
    opts: &options::Options,
    cert_cap: Option<memory::Bytes>,
) -> settings::Settings {
    let mut s = settings::Settings::default();

    s.search.frontier.memory.hard = Some(memory::Bytes::new(opts.tree_memory.as_bytes()));

    if opts.presolve == options::Presolve::Disabled {
        s.presolve = presolve_settings::Settings::off();
    }

    s.cuts = match opts.cuts {
        options::Cuts::Off => cut_families::Families::of(cut_families::Mode::Off),
        options::Cuts::Standard => s.cuts,
        options::Cuts::Aggressive => s.cuts.with(cut::Family::Implied),
    };

    if opts.heuristics == options::Heuristics::Off {
        s = s.without_heuristics();
    }

    if let Some(cap) = cert_cap {
        s.ties = settings::Ties::Allowance(work::Units::new(0));
        s = s.certified(cap);
    }

    s
}

pub(crate) fn resolve_budget(budget: options::Budget) -> ResolvedBudget {
    match budget {
        // Keep TickClock metering and grain pacing active identically under Unlimited and finite
        // Ticks budgets so Budget::Ticks(large) matches Budget::Unlimited bit-for-bit.
        options::Budget::Unlimited => ResolvedBudget {
            planned: work::Units::new(UNLIMITED_BUDGET),
            limit: work::Limit::At(work::Units::new(u64::MAX)),
        },
        options::Budget::Ticks(ticks) => ResolvedBudget {
            planned: work::Units::new(UNLIMITED_BUDGET),
            limit: work::Limit::At(work::Units::new(ticks.get())),
        },
    }
}

pub(crate) fn stage_acceptance(problem: &problem::MipProblem) -> acceptor::Acceptance {
    let has_continuous = problem
        .columns()
        .iter()
        .any(|(_, c)| c.integrality() == column::Integrality::Continuous);
    match has_continuous || !problem.families().is_empty() {
        true => acceptor::Acceptance::Refusing,
        false => acceptor::Acceptance::Every,
    }
}

pub(crate) fn summarize_session(session_end: &lex::End) -> SessionSummary<'_> {
    let level_id = |idx: usize| model::LevelId::from_slot(u32::try_from(idx).unwrap_or(u32::MAX));
    match session_end {
        lex::End::Solved { records, ended } => SessionSummary {
            records: records.as_slice(),
            ended_reason: Some(*ended),
            infeasible_at: None,
            stopped_at: None,
            opened_levels: records.len(),
        },
        lex::End::Unsolved { records, ended } => SessionSummary {
            records: records.as_slice(),
            ended_reason: Some(*ended),
            infeasible_at: None,
            stopped_at: None,
            opened_levels: records.len(),
        },
        lex::End::Infeasible { records } => SessionSummary {
            records: records.as_slice(),
            ended_reason: None,
            infeasible_at: Some(level_id(records.len())),
            stopped_at: None,
            opened_levels: records.len().saturating_add(1),
        },
        lex::End::Stopped { records, at, ended } => SessionSummary {
            records: records.as_slice(),
            ended_reason: Some(*ended),
            infeasible_at: None,
            stopped_at: Some(level_id(*at)),
            opened_levels: at.saturating_add(1),
        },
    }
}

pub(crate) fn first_unbounded_candidate(
    records: &[record::Record],
    level_count: usize,
) -> Option<model::LevelId> {
    for idx in 0..level_count {
        let level_id = model::LevelId::from_slot(u32::try_from(idx).unwrap_or(u32::MAX));
        let Some(rec) = records.get(idx) else {
            return Some(level_id);
        };
        if rec.status() != record::Status::Proven {
            return rec.bound().is_none().then_some(level_id);
        }
    }

    None
}

pub(crate) fn assemble_outcome(
    mdl: &model::Model,
    job: &job::Job,
    assembly: OutcomeAssembly<'_>,
) -> solve::Outcome {
    let session_status = SessionStatus {
        infeasible_at: assembly.summary.infeasible_at,
        stopped_at: assembly.summary.stopped_at,
        unbounded_level: assembly.unbounded_level,
        undecided: assembly.stats.undecided_points,
    };
    let level_outcomes = build_level_outcomes(
        mdl,
        assembly.summary.records,
        assembly.witness,
        &session_status,
    );
    let overall_status =
        aggregate_status(&level_outcomes, &session_status, assembly.witness.is_some());
    let stop_reason = compute_stop_reason(overall_status, assembly.summary.ended_reason, job);
    let first_objective = level_outcomes.first().and_then(|l| l.objective.clone());
    let first_bound = level_outcomes.first().and_then(|l| l.bound.clone());
    let solution = assembly.witness.map(|w| {
        solve::Solution::new(
            w.values()
                .iter()
                .cloned()
                .map(exact::Rational::from_big)
                .collect(),
        )
    });

    solve::Outcome::from_parts(solve::OutcomeParts {
        status: overall_status,
        stop_reason,
        objective: first_objective,
        bound: first_bound,
        root_bound: assembly.root_bound,
        solution,
        ray: assembly.ray,
        levels: level_outcomes,
        stats: assembly.stats,
        certificate: assembly.certificate,
    })
}

pub(crate) fn build_level_outcomes(
    mdl: &model::Model,
    records: &[record::Record],
    witness: Option<&oracle::Witness>,
    session: &SessionStatus,
) -> Vec<solve::LevelOutcome> {
    let mut out = Vec::with_capacity(mdl.num_levels());
    for idx in 0..mdl.num_levels() {
        let sense = mdl
            .senses()
            .get(idx)
            .copied()
            .unwrap_or(model::Sense::Minimize);
        let lvl_id = model::LevelId::from_slot(u32::try_from(idx).unwrap_or(u32::MAX));
        let rec = records.get(idx);
        let witness_val = witness
            .and_then(|w| w.exact_level(lvl_id.to_internal()))
            .cloned()
            .map(exact::Rational::from_big)
            .or_else(|| {
                rec.and_then(|r| r.value())
                    .map(exact::Rational::from_internal)
            });
        let rec_bound = rec
            .and_then(|r| r.bound())
            .map(exact::Rational::from_internal);
        let after_unbounded = session.unbounded_level.is_some_and(|u| lvl_id > u);
        let status = if session.infeasible_at == Some(lvl_id) {
            match (witness_val.is_some(), session.undecided > 0) {
                (true, _) => solve::Status::Feasible,
                (false, true) => solve::Status::Unproven,
                (false, false) => solve::Status::Infeasible,
            }
        } else if session.infeasible_at.is_some_and(|inf| lvl_id > inf) {
            match session.undecided > 0 {
                true => solve::Status::Unproven,
                false => solve::Status::Infeasible,
            }
        } else if session.unbounded_level == Some(lvl_id) {
            match witness.is_some() {
                true => solve::Status::Unbounded,
                false => solve::Status::InfeasibleOrUnbounded,
            }
        } else if after_unbounded {
            solve::Status::Unknown
        } else if let Some(r) = rec {
            let stopped_here = session.stopped_at.is_some_and(|at| lvl_id >= at);
            let proven = session.undecided == 0
                && !stopped_here
                && (r.status() == record::Status::Proven
                    || matches!((r.value(), r.bound()), (Some(v), Some(b)) if b >= v));
            match (proven, witness_val.is_some(), session.undecided > 0) {
                (true, true, _) => solve::Status::Optimal,
                (false, true, _) => solve::Status::Feasible,
                (_, false, true) => solve::Status::Unproven,
                _ => solve::Status::Unknown,
            }
        } else if session.undecided > 0 {
            solve::Status::Unproven
        } else {
            solve::Status::Unknown
        };
        let objective = match status {
            solve::Status::Infeasible
            | solve::Status::Unknown
            | solve::Status::InfeasibleOrUnbounded => None,
            _ => witness_val.map(|v| orient_value(v, sense)),
        };
        let bound = match (after_unbounded, status) {
            (true, _)
            | (_, solve::Status::Infeasible)
            | (_, solve::Status::Unbounded)
            | (_, solve::Status::InfeasibleOrUnbounded) => None,
            _ => rec_bound.map(|b| orient_value(b, sense)),
        };
        out.push(solve::LevelOutcome {
            level: lvl_id,
            status,
            objective,
            bound,
        });
    }

    out
}

pub(crate) fn aggregate_status(
    levels: &[solve::LevelOutcome],
    session: &SessionStatus,
    has_witness: bool,
) -> solve::Status {
    if session.infeasible_at.is_some() {
        return match (has_witness, session.undecided > 0) {
            (true, _) => solve::Status::Feasible,
            (false, true) => solve::Status::Unproven,
            (false, false) => solve::Status::Infeasible,
        };
    }
    if session.unbounded_level.is_some() {
        return match has_witness {
            true => solve::Status::Unbounded,
            false => solve::Status::InfeasibleOrUnbounded,
        };
    }
    if session.undecided == 0
        && !levels.is_empty()
        && levels.iter().all(|l| l.status == solve::Status::Optimal)
    {
        return solve::Status::Optimal;
    }

    match (has_witness, session.undecided > 0) {
        (true, _) => solve::Status::Feasible,
        (false, true) => solve::Status::Unproven,
        (false, false) => solve::Status::Unknown,
    }
}

pub(crate) fn compute_stop_reason(
    status: solve::Status,
    ended_reason: Option<portfolio::Ended>,
    job: &job::Job,
) -> solve::StopReason {
    if matches!(
        status,
        solve::Status::Optimal
            | solve::Status::Infeasible
            | solve::Status::Unbounded
            | solve::Status::InfeasibleOrUnbounded
    ) {
        return solve::StopReason::Completed;
    }
    if let Some(cause) = job.stopped() {
        return match cause {
            stop::Cause::Clock => solve::StopReason::TimeLimit,
            stop::Cause::Memory => solve::StopReason::MemoryLimit,
            stop::Cause::Limit | stop::Cause::Frame => solve::StopReason::WorkLimit,
            stop::Cause::Abort => solve::StopReason::Aborted,
        };
    }

    match ended_reason {
        Some(portfolio::Ended::Clock) => solve::StopReason::TimeLimit,
        Some(portfolio::Ended::Memory) => solve::StopReason::MemoryLimit,
        Some(portfolio::Ended::Budget | portfolio::Ended::Limit) => solve::StopReason::WorkLimit,
        Some(portfolio::Ended::Abort) => solve::StopReason::Aborted,
        None => solve::StopReason::Completed,
    }
}

const UNLIMITED_BUDGET: u64 = i64::MAX as u64 / 4;

pub(crate) fn orient_value(val: exact::Rational, sense: model::Sense) -> exact::Rational {
    match sense {
        model::Sense::Minimize => val,
        model::Sense::Maximize => val.negated(),
    }
}

#[cfg(test)]
mod tests {
    use milp_core::control::memory;
    use milp_core::model::ratio;
    use milp_search::member::neighbourhood;
    use milp_search::settings;
    use milp_search::tree::{propagate, settings as search_settings};

    use crate::engine::settings as map_settings;
    use crate::options;

    #[test]
    fn build_settings_enables_tree_rins_and_rens_floor_and_disables_for_heuristics_off_and_certified()
     {
        let defaults = settings::Settings::default();
        assert_eq!(
            defaults.search.propagation.hold,
            search_settings::HoldPropagate::On
        );
        let Ok(quarter) = ratio::Ratio::new(1, 4) else {
            assert!(ratio::Ratio::new(1, 4).is_ok());
            return;
        };
        let Ok(tenth) = ratio::Ratio::new(1, 10) else {
            assert!(ratio::Ratio::new(1, 10).is_ok());
            return;
        };
        assert_eq!(defaults.heuristics.neighbourhood.floor, quarter);
        assert_eq!(
            defaults.search.propagation.store,
            propagate::Settings {
                implications: propagate::Switch::On,
                cliques: propagate::Switch::On,
                level: propagate::Mode::Level,
                build: propagate::Build::After(8),
                ..propagate::Settings::default()
            }
        );
        assert_eq!(
            defaults.search.frontier.rins,
            search_settings::tree::Tree::rins(
                search_settings::Nodes::new(32),
                search_settings::Nodes::new(8),
                search_settings::Nodes::new(8),
                tenth,
                defaults.grain,
            )
        );

        let default_built = map_settings::build_settings(&options::Options::default(), None);
        assert_eq!(
            default_built.search.propagation.hold,
            search_settings::HoldPropagate::On
        );
        assert_eq!(default_built.heuristics.neighbourhood.floor, quarter);
        assert_eq!(
            default_built.search.propagation.store,
            defaults.search.propagation.store
        );
        assert_eq!(
            default_built.search.frontier.rins,
            defaults.search.frontier.rins
        );

        let no_heur = options::Options {
            heuristics: options::Heuristics::Off,
            ..options::Options::default()
        };
        let built_no_heur = map_settings::build_settings(&no_heur, None);
        assert_eq!(
            built_no_heur.search.frontier.rins,
            search_settings::tree::Tree::Off
        );
        assert_eq!(
            built_no_heur.heuristics.neighbourhood.switch,
            neighbourhood::Switch::Off
        );
        assert_eq!(
            built_no_heur.search.propagation.store,
            default_built.search.propagation.store
        );
        assert_eq!(
            built_no_heur.search.propagation.hold,
            search_settings::HoldPropagate::On
        );

        let built_cert = map_settings::build_settings(
            &options::Options::default(),
            Some(memory::Bytes::new(1 << 20)),
        );
        assert_eq!(
            built_cert.search.frontier.rins,
            search_settings::tree::Tree::Off
        );
        assert_eq!(
            built_cert.search.propagation.store.implications,
            propagate::Switch::Off
        );
        assert_eq!(
            built_cert.search.propagation.store.cliques,
            propagate::Switch::Off
        );
        assert_eq!(
            built_cert.search.propagation.hold,
            search_settings::HoldPropagate::Off
        );
        assert!(built_cert.certificate.on());
    }

    #[test]
    fn undecided_completions_preserve_feasible_status_and_block_proofs() {
        let level = crate::model::LevelId::from_slot(0);
        let levels = vec![crate::solve::LevelOutcome {
            level,
            status: crate::solve::Status::Feasible,
            objective: Some(crate::exact::Rational::from(42)),
            bound: Some(crate::exact::Rational::from(10)),
        }];
        let undecided_session = map_settings::SessionStatus {
            infeasible_at: None,
            stopped_at: None,
            unbounded_level: None,
            undecided: 1,
        };
        assert_eq!(
            map_settings::aggregate_status(&levels, &undecided_session, true),
            crate::solve::Status::Feasible
        );
        assert_eq!(
            map_settings::aggregate_status(&[], &undecided_session, false),
            crate::solve::Status::Unproven
        );
        let inf_session = map_settings::SessionStatus {
            infeasible_at: Some(level),
            ..undecided_session
        };
        assert_eq!(
            map_settings::aggregate_status(&[], &inf_session, false),
            crate::solve::Status::Unproven
        );
        assert_eq!(
            map_settings::aggregate_status(&[], &inf_session, true),
            crate::solve::Status::Feasible
        );
    }
}
