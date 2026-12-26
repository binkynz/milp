//! Numerically safe Gomory mixed-integer cuts from optimal LP session tableau rows.
//!
//! Reads basis headers and `B^{-1}` rows strictly through [`session::LpTableau`],
//! scales rational multipliers into exact bounded integers, reconciles node vs. level bound
//! authorities, applies exact `i128` complemented MIR rounding, and attaches full proof metadata.
//!
//! # References
//!
//! - Ralph E. Gomory (1960). An algorithm for the mixed integer problem. Research Memorandum
//!   RM-2597, The RAND Corporation, Santa Monica.
//! - William Cook, Sanjeeb Dash, Ricardo Fukasawa, Marcos Goycoolea (2009). Numerically safe
//!   Gomory mixed-integer cuts. INFORMS Journal on Computing 21(4):641-649.
//! - Leon Eifler, Ambros Gleixner (2024). Safe and verified Gomory mixed-integer cuts in a
//!   rational mixed-integer program framework. SIAM Journal on Optimization 34(1):742-763.

pub(crate) mod tableau;

mod derive;
mod multipliers;

use std::collections::BTreeMap;

use milp_core::clock;
use milp_core::problem::{column, constraint};
use milp_core::row_origin;
use milp_core::space::validity;
use milp_core::util;
use milp_exact::integer;
use milp_model::kernel::{cut, structure};
use milp_model::lp_bridge::{basis, session};

use crate::env as separate;
use crate::families::gomory::tableau as gomory_tableau;
use crate::settings;

pub(super) const BOUND_MAGNITUDE_LIMIT: i64 = 1_i64 << 50;

/// Smooth row-count taper for extra Gomory cut support allowance above `max_support`.
struct SupportBudgetPolicy {
    full_bonus_rows: usize,
    floor_bonus_rows: usize,
    floor_divisor: usize,
}

impl SupportBudgetPolicy {
    const FULL_BONUS_ROWS: usize = 512;
    const FLOOR_BONUS_ROWS: usize = 2_048;
    const FLOOR_DIVISOR: usize = 4;

    const DEFAULT: Self = Self {
        full_bonus_rows: Self::FULL_BONUS_ROWS,
        floor_bonus_rows: Self::FLOOR_BONUS_ROWS,
        floor_divisor: Self::FLOOR_DIVISOR,
    };

    fn bonus(&self, rows: usize, cols: usize) -> usize {
        let floor_bonus = cols / self.floor_divisor.max(1);
        if rows <= self.full_bonus_rows || self.floor_bonus_rows <= self.full_bonus_rows {
            cols
        } else if rows >= self.floor_bonus_rows {
            floor_bonus
        } else {
            let span =
                util::sat_u64(self.floor_bonus_rows.saturating_sub(self.full_bonus_rows)).max(1);
            let remaining = u64::try_from(self.floor_bonus_rows.saturating_sub(rows)).unwrap_or(0);
            let extra = util::sat_u64(cols.saturating_sub(floor_bonus));
            let taper = u128::from(extra).saturating_mul(u128::from(remaining)) / u128::from(span);

            floor_bonus.saturating_add(usize::try_from(taper).unwrap_or(usize::MAX))
        }
    }
}

/// Largest cut support admitted: the base limit plus its smooth bonus, under the round's cap.
fn support_limit(env: &separate::SeparationEnv<'_>) -> usize {
    let cfg = env.control.settings.gomory;
    let rows = env.model.problem.constraints().linear_count();
    let cols = env.model.problem.columns().len();
    let nnz_mult = usize::try_from(env.control.settings.policy.budget.nnz_mult.get()).unwrap_or(8);
    let nnz_cap = rows.max(1).saturating_add(cols).saturating_mul(nnz_mult);
    let smooth = cfg
        .max_support
        .as_usize()
        .saturating_add(SupportBudgetPolicy::DEFAULT.bonus(rows, cols))
        .min(nnz_cap);

    cfg.support_cap
        .map_or(smooth, |cap| smooth.min(cap.as_usize()))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct CandidateRow {
    position_slot: u32,
    var: gomory_tableau::TableauVar,
    score: f64,
}

/// Active LP session row mapping associating appended [`basis::DynamicRowId`] handles
/// with pool cut snapshots during tableau separation.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct TableauRowMapping<'a> {
    /// Appended active cut mapping dynamic session row handles to [`separate::ActiveCutSnapshot`].
    pub active_cut_rows: Vec<(basis::DynamicRowId, separate::ActiveCutSnapshot<'a>)>,
}

impl<'a> TableauRowMapping<'a> {
    /// Constructs a [`TableauRowMapping`] with appended active cut mappings.
    #[must_use]
    pub const fn new(
        active_cut_rows: Vec<(basis::DynamicRowId, separate::ActiveCutSnapshot<'a>)>,
    ) -> Self {
        Self { active_cut_rows }
    }

    /// Creates an empty [`TableauRowMapping`] with zero appended cut rows.
    #[must_use]
    pub const fn empty() -> Self {
        Self::new(Vec::new())
    }
}

pub(super) enum DeriveOutcome {
    Cut(Box<cut::Cut>),
    NoCut,
    SkippedBudget,
    Stopped,
}

/// Incremental work meter with abort-only frame-expiry checks for Gomory separation.
///
/// Stop caps are consulted solely to stop promptly and never to rank, defer, or select candidates;
/// enclosing budget frames size the scan and inversion slices strictly deterministically.
pub(super) struct GomoryMeter<'a> {
    pub(super) work: u64,
    budget: u64,
    clock: Option<&'a mut clock::DetClock>,
}

impl<'a> GomoryMeter<'a> {
    pub(super) fn new(budget: u64, clock: Option<&'a mut clock::DetClock>) -> Self {
        Self {
            work: 0,
            budget,
            clock,
        }
    }

    pub(super) fn charge(&mut self, ops: u64) {
        if ops == 0 {
            return;
        }
        self.work = self.work.saturating_add(ops);
        if let Some(clk) = self.clock.as_deref_mut() {
            clk.record(clock::CounterFamily::Cut, ops);
        }
    }

    pub(super) fn is_expired(&self) -> bool {
        self.clock
            .as_deref()
            .is_some_and(clock::DetClock::is_frame_expired)
    }

    pub(super) fn frame_remaining_ops(&self) -> Option<u64> {
        let clk = self.clock.as_deref()?;
        let rem_sub = clk.frame_budget_remaining_sub_ticks()?;
        let rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
        Some(rem_sub / rate)
    }

    pub(super) const fn budget(&self) -> u64 {
        self.budget
    }

    pub(super) const fn fits_pass_budget(&self, est_ops: u64) -> bool {
        est_ops <= self.budget
    }
}

/// Separates exact Gomory mixed-integer cuts from an optimal [`session::LpSession`] tableau.
#[must_use]
pub fn separate_session(
    lp_session: &mut session::LpSession,
    mapping: &TableauRowMapping<'_>,
    env: &separate::SeparationEnv<'_>,
) -> separate::SeparationResult {
    separate_session_clocked(lp_session, mapping, env, None)
}

/// Separates exact Gomory mixed-integer cuts while charging work incrementally onto `det_clock`;
/// stop caps abort promptly without steering choice, while enclosing budget frames cap scan and inversion slices.
pub(crate) fn separate_session_clocked(
    lp_session: &mut session::LpSession,
    mapping: &TableauRowMapping<'_>,
    env: &separate::SeparationEnv<'_>,
    det_clock: Option<&mut clock::DetClock>,
) -> separate::SeparationResult {
    if env.control.budget == 0 {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), 0);
    }
    let mut meter = GomoryMeter::new(env.control.budget, det_clock);
    if meter.is_expired() {
        return separate::SeparationResult::completed(Vec::new(), 0);
    }

    let cfg = env.control.settings.gomory;
    let away = crate::settings::ppm_to_f64(cfg.away);
    let max_cand = cfg.candidates.as_usize();

    let mut active_cuts: BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'_>> =
        BTreeMap::new();
    let mut dynamic_to_cut: BTreeMap<basis::DynamicRowId, row_origin::RowRef> = BTreeMap::new();
    for (dyn_id, snap) in &mapping.active_cut_rows {
        dynamic_to_cut.insert(*dyn_id, snap.row_ref);
        if structure::is_valid_at(snap.validity, env.scope.level, env.scope.lineage)
            && (cfg.scope == settings::GomoryScope::Node
                || snap.validity.region() == validity::Region::Global)
        {
            active_cuts.insert(snap.row_ref, snap.clone());
        }
    }

    let col_statuses: Vec<Option<basis::BasisStatus>>;
    let row_statuses: Vec<Option<basis::BasisStatus>>;
    let mut cand_pos = Vec::new();
    let mut inv_rows: Vec<(CandidateRow, Vec<(gomory_tableau::TableauRowOrigin, f64)>)> =
        Vec::new();

    {
        let Some(mut tab) = lp_session.tableau(env.model.problem) else {
            return separate::SeparationResult::completed(Vec::new(), 0);
        };
        col_statuses = tab.col_statuses().to_vec();
        row_statuses = tab.constraint_row_statuses().to_vec();

        let header = tab.header();
        let base_header_budget = env
            .control
            .budget
            .checked_div(3)
            .unwrap_or(env.control.budget)
            .max(env.control.budget.min(64));
        let header_budget = meter
            .frame_remaining_ops()
            .map_or(base_header_budget, |rem| {
                if rem >= env.control.budget {
                    base_header_budget
                } else {
                    base_header_budget.min((rem / 3).max(rem.min(8)))
                }
            });
        for (scan_idx, (pos, basic)) in header.into_iter().enumerate() {
            if scan_idx % 8 == 0 {
                meter.charge(1);
                if meter.work >= header_budget || env.is_cancelled() || meter.is_expired() {
                    break;
                }
            }
            let pos_slot = pos.slot();
            let Some(basic_var) = basic else {
                continue;
            };
            let (var, frac, weight) = match basic_var {
                session::LpTableauBasic::Column(col) => {
                    let Some(cdef) = env.model.problem.columns().get(col) else {
                        continue;
                    };
                    if cdef.integrality() != column::Integrality::Integer {
                        continue;
                    }
                    let val = env.relaxation.value(col);
                    let frac = (val - val.round()).abs();
                    if !frac.is_finite() || frac < away {
                        continue;
                    }
                    (
                        gomory_tableau::TableauVar::Column(col),
                        frac,
                        tab.edge_weight(&pos).unwrap_or(1.0),
                    )
                }
                session::LpTableauBasic::ProblemRow(cid) => {
                    let Some(con) = env.model.problem.constraints().get(cid) else {
                        continue;
                    };
                    let frac = match con.kind() {
                        constraint::ConstraintKind::Linear(lin) => {
                            let terms = lin.terms();
                            // Integrality sweep, gcd fold, and activity sum each touch every term.
                            meter.charge(util::sat_u64(terms.len()));
                            if env.is_cancelled() || meter.is_expired() {
                                break;
                            }
                            let all_int = !terms.is_empty()
                                && terms.iter().all(|&(c, _)| {
                                    env.model.problem.columns().get(c).is_some_and(|col| {
                                        col.integrality() == column::Integrality::Integer
                                    })
                                });
                            if !all_int {
                                continue;
                            }
                            let gcd_u64 = terms.iter().fold(0_u64, |acc, &(_, v)| {
                                integer::gcd_u64(acc, v.unsigned_abs())
                            });
                            let div_f = (gcd_u64.max(1)) as f64;
                            let act: f64 = terms
                                .iter()
                                .map(|&(c, v)| (v as f64) * env.relaxation.value(c))
                                .sum();
                            let scaled = act / div_f;
                            (scaled - scaled.round()).abs()
                        }
                        constraint::ConstraintKind::Cardinality(card) => {
                            let cols = card.columns();
                            meter.charge(util::sat_u64(cols.len()));
                            if env.is_cancelled() || meter.is_expired() {
                                break;
                            }
                            let all_int = !cols.is_empty()
                                && cols.iter().all(|&c| {
                                    env.model.problem.columns().get(c).is_some_and(|col| {
                                        col.integrality() == column::Integrality::Integer
                                    })
                                });
                            if !all_int {
                                continue;
                            }
                            let act: f64 = cols.iter().map(|&c| env.relaxation.value(c)).sum();
                            (act - act.round()).abs()
                        }
                        _ => continue,
                    };
                    if !frac.is_finite() || frac < away {
                        continue;
                    }
                    (
                        gomory_tableau::TableauVar::ProblemRow(cid),
                        frac,
                        tab.edge_weight(&pos).unwrap_or(1.0),
                    )
                }
            };
            let score = frac / weight.max(1e-6).sqrt();
            cand_pos.push((
                CandidateRow {
                    position_slot: pos_slot,
                    var,
                    score,
                },
                pos,
            ));
        }

        cand_pos.sort_by(|(l, _), (r, _)| {
            r.score
                .total_cmp(&l.score)
                .then_with(|| l.position_slot.cmp(&r.position_slot))
        });
        cand_pos.truncate(max_cand);

        let base_inv_budget = env
            .control
            .budget
            .saturating_mul(3)
            .checked_div(5)
            .unwrap_or(env.control.budget)
            .max(env.control.budget.min(128));
        let inv_budget = meter.frame_remaining_ops().map_or(base_inv_budget, |rem| {
            if meter.work.saturating_add(rem) >= env.control.budget {
                base_inv_budget
            } else {
                base_inv_budget.min(meter.work.saturating_add(rem.saturating_mul(3) / 5))
            }
        });
        for (cand, pos_ref) in &cand_pos {
            if env.is_cancelled() || meter.is_expired() || meter.work >= inv_budget {
                break;
            }
            if let Some(raw_buf) = tab.inverse_row(pos_ref)
                && !raw_buf.is_empty()
            {
                meter.charge(u64::try_from(raw_buf.len()).unwrap_or(0).saturating_mul(2));
                if env.is_cancelled() || meter.is_expired() {
                    break;
                }
                let mut mapped = Vec::with_capacity(raw_buf.len());
                for (orig, rho_val) in raw_buf {
                    match orig {
                        session::LpTableauRowOrigin::Problem(cid) => {
                            mapped.push((gomory_tableau::TableauRowOrigin::Problem(cid), rho_val));
                        }
                        session::LpTableauRowOrigin::Dynamic(dyn_id) => {
                            if let Some(&rref) = dynamic_to_cut.get(&dyn_id) {
                                mapped.push((gomory_tableau::TableauRowOrigin::Cut(rref), rho_val));
                            }
                        }
                    }
                }
                if !mapped.is_empty() {
                    inv_rows.push((*cand, mapped));
                }
            }
        }
    }

    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), meter.work);
    }
    if meter.is_expired() {
        return separate::SeparationResult::completed(Vec::new(), meter.work);
    }

    let limits = gomory_tableau::GomoryLimits {
        away_rhs: crate::settings::ppm_to_f64(cfg.away_rhs),
        min_eff: cfg.min_efficacy.approximate(),
        max_support: support_limit(env),
        max_range: u128::from(cfg.max_range),
    };
    let statuses = gomory_tableau::TableauStatuses {
        active_cuts: &active_cuts,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
    };
    let ctx = gomory_tableau::GomoryContext {
        env,
        statuses,
        limits,
    };

    // Level-scoped Gomory cuts read the model's own column boxes; build that view once per pass
    // (one sweep over the columns) instead of once per rounding trial.
    let level_sides = if inv_rows.is_empty() {
        None
    } else {
        derive::level_bound_sides(env, &mut meter)
    };
    if env.is_cancelled() {
        return separate::SeparationResult::cancelled(Vec::new(), meter.work);
    }
    if meter.is_expired() {
        return separate::SeparationResult::completed(Vec::new(), meter.work);
    }
    let bound_sides = level_sides.as_deref().unwrap_or(env.relaxation.col_sides);

    let mut cuts = Vec::new();
    let mut row_norms: BTreeMap<gomory_tableau::TableauRowOrigin, u64> = BTreeMap::new();
    for (cand, raw_rho) in inv_rows {
        if env.is_cancelled() {
            return separate::SeparationResult::cancelled(cuts, meter.work);
        }
        if meter.is_expired() {
            return separate::SeparationResult::completed(cuts, meter.work);
        }
        match derive::derive_gmi_cut(
            &ctx,
            cand,
            &raw_rho,
            bound_sides,
            &mut row_norms,
            &mut meter,
        ) {
            DeriveOutcome::Cut(c) => cuts.push(*c),
            DeriveOutcome::NoCut | DeriveOutcome::SkippedBudget => {}
            DeriveOutcome::Stopped => {
                return if env.is_cancelled() {
                    separate::SeparationResult::cancelled(cuts, meter.work)
                } else {
                    separate::SeparationResult::completed(cuts, meter.work)
                };
            }
        }
        if meter.work >= env.control.budget {
            break;
        }
    }

    separate::SeparationResult::completed(cuts, meter.work)
}

/// Derives a single numerically safe Gomory mixed-integer cut directly from an explicit
/// `B^{-1}` row multiplier vector `(TableauRowOrigin, f64)` and basis status snapshot.
#[must_use]
pub fn separate_explicit_row(
    env: &separate::SeparationEnv<'_>,
    basic_var: gomory_tableau::TableauVar,
    raw_rho: &[(gomory_tableau::TableauRowOrigin, f64)],
    col_statuses: &[Option<basis::BasisStatus>],
    row_statuses: &[Option<basis::BasisStatus>],
    active_cuts: &[separate::ActiveCutSnapshot<'_>],
) -> Option<cut::Cut> {
    let cfg = env.control.settings.gomory;
    let active_map: BTreeMap<row_origin::RowRef, separate::ActiveCutSnapshot<'_>> = active_cuts
        .iter()
        .filter(|ac| {
            structure::is_valid_at(ac.validity, env.scope.level, env.scope.lineage)
                && (cfg.scope == settings::GomoryScope::Node
                    || ac.validity.region() == validity::Region::Global)
        })
        .map(|ac| (ac.row_ref, ac.clone()))
        .collect();
    let limits = gomory_tableau::GomoryLimits {
        away_rhs: crate::settings::ppm_to_f64(cfg.away_rhs),
        min_eff: cfg.min_efficacy.approximate(),
        max_support: support_limit(env),
        max_range: u128::from(cfg.max_range),
    };
    let statuses = gomory_tableau::TableauStatuses {
        active_cuts: &active_map,
        col_statuses,
        row_statuses,
    };
    let ctx = gomory_tableau::GomoryContext {
        env,
        statuses,
        limits,
    };
    let mut meter = GomoryMeter::new(env.control.budget, None);
    let level_sides = derive::level_bound_sides(env, &mut meter);
    let bound_sides = level_sides.as_deref().unwrap_or(env.relaxation.col_sides);
    let mut row_norms: BTreeMap<gomory_tableau::TableauRowOrigin, u64> = BTreeMap::new();
    match derive::derive_gmi_cut(
        &ctx,
        CandidateRow {
            position_slot: 0,
            var: basic_var,
            score: 1.0,
        },
        raw_rho,
        bound_sides,
        &mut row_norms,
        &mut meter,
    ) {
        DeriveOutcome::Cut(c) => Some(*c),
        DeriveOutcome::NoCut | DeriveOutcome::SkippedBudget | DeriveOutcome::Stopped => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use milp_core::problem::{self, builder, constraint, objective};
    use milp_core::{clock, domain};
    use milp_exact::number;
    use milp_model::kernel::{cut, structure};
    use milp_model::lp_bridge::{basis, session};
    use milp_model::policy;

    use crate::env as separate;
    use crate::exact;
    use crate::families::gomory;
    use crate::families::gomory::tableau as gomory_tableau;
    use crate::settings;

    // Odd cycle `x_i + x_{i+1} <= 1` over three binaries, whose LP optimum is all-half, with each
    // edge posed as a cardinality row or as an all-ones linear row.
    fn odd_cycle(as_cardinality: bool) -> problem::Problem {
        let mut b = builder::Builder::new();
        let [x0, x1, x2] = std::array::from_fn(|_| b.add_binary().expect("bin"));
        for (ends, tag) in [[x0, x1], [x1, x2], [x2, x0]].into_iter().zip(0_u32..) {
            let origin = constraint::Origin::Model(constraint::Tag::new(tag));
            if as_cardinality {
                b.add_cardinality(ends, constraint::CardinalitySense::AtMost, 1, origin)
            } else {
                let terms = ends.into_iter().map(|c| (c, 1)).collect();
                b.add_linear_domain(terms, domain::Range::AtMost(1), origin)
            }
            .expect("edge");
        }
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let is_cardinality = prob
            .constraints()
            .iter()
            .all(|(_, con)| matches!(con.kind(), constraint::ConstraintKind::Cardinality(_)));
        assert_eq!(is_cardinality, as_cardinality);
        prob
    }

    fn odd_cycle_env<'a>(
        prob: &'a problem::Problem,
        st: &'a structure::Structure,
        relaxation: separate::RelaxationState<'a>,
        scope: settings::GomoryScope,
    ) -> separate::SeparationEnv<'a> {
        let mut cfg = settings::CutSettings::default();
        cfg.gomory.scope = scope;
        separate::SeparationEnv::new(
            separate::ModelContext::new(prob, st),
            relaxation,
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(cfg, u64::MAX, None))
    }

    // Cut for the first column from an explicit all-half tableau row.
    fn odd_cycle_explicit_cut(as_cardinality: bool, scope: settings::GomoryScope) -> cut::Cut {
        let prob = odd_cycle(as_cardinality);
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &[0.5; 3]);
        let env = odd_cycle_env(&prob, &st, relaxation, scope);
        let rho: Vec<_> = prob
            .constraints()
            .iter()
            .zip([0.5, -0.5, 0.5])
            .map(|((cid, _), w)| (gomory_tableau::TableauRowOrigin::Problem(cid), w))
            .collect();
        let (x0, _) = prob.columns().iter().next().expect("x0");
        gomory::separate_explicit_row(
            &env,
            gomory_tableau::TableauVar::Column(x0),
            &rho,
            &[Some(basis::BasisStatus::Basic); 3],
            &[Some(basis::BasisStatus::Upper); 3],
            &[],
        )
        .expect("odd-cycle cut")
    }

    // Cuts and work of a clocked pass over the live tableau of the solved relaxation.
    fn odd_cycle_session_pass(
        as_cardinality: bool,
        scope: settings::GomoryScope,
    ) -> separate::SeparationResult {
        let prob = odd_cycle(as_cardinality);
        let st = structure::Structure::new();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = session::LpRequest::from_policy(&lp_pol);
        let session::LpOutcome::Optimal { primal, .. } =
            lp.solve(req, None, &mut clk).expect("solve")
        else {
            panic!("odd-cycle relaxation is feasible and bounded");
        };
        assert!(primal.iter().all(|v| (v - 0.5).abs() < 1e-9));
        let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
        let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
        let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &primal);
        let env = odd_cycle_env(&prob, &st, relaxation, scope);
        let before = clk.family_count(clock::CounterFamily::Cut);
        let mapping = gomory::TableauRowMapping::empty();
        let res = gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(&mut clk));
        let recorded = clk.family_count(clock::CounterFamily::Cut) - before;
        assert_eq!(recorded, res.work);
        res
    }

    fn assert_same_cut(card: &cut::Cut, lin: &cut::Cut) {
        assert!(card.efficacy(&[0.5; 3]) > 0.0);
        assert_eq!(card.terms(), lin.terms());
        assert_eq!(card.upper(), lin.upper());
        assert_eq!(card.proof().evidence, lin.proof().evidence);
    }

    #[test]
    fn cardinality_rows_derive_the_same_cut_as_all_ones_linear_rows() {
        for scope in [settings::GomoryScope::Node, settings::GomoryScope::Level] {
            assert_same_cut(
                &odd_cycle_explicit_cut(true, scope),
                &odd_cycle_explicit_cut(false, scope),
            );

            let card = odd_cycle_session_pass(true, scope);
            let lin = odd_cycle_session_pass(false, scope);
            assert!(!card.cuts.is_empty(), "{scope:?} dropped every row");
            assert_eq!(card.cuts.len(), lin.cuts.len());
            for (c, l) in card.cuts.iter().zip(&lin.cuts) {
                assert_same_cut(c, l);
            }
            assert_eq!(card.work, lin.work);
        }
    }

    #[test]
    fn support_budget_policy_scales_smoothly_with_columns_without_truncation_cliff() {
        let low_row_medium_wide = gomory::SupportBudgetPolicy::DEFAULT.bonus(126, 2_700);
        assert_eq!(low_row_medium_wide, 2_700);

        let small_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(100, 127_000);
        assert_eq!(small_rows_wide_cols, 127_000);

        let mid_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(512, 127_000);
        assert_eq!(mid_rows_wide_cols, 127_000);

        let large_rows_mod_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 8_000);
        assert_eq!(large_rows_mod_cols, 2_000);

        let large_rows_wide_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 20_000);
        assert_eq!(large_rows_wide_cols, 5_000);

        let large_rows_wider_cols = gomory::SupportBudgetPolicy::DEFAULT.bonus(2_048, 40_000);
        assert_eq!(large_rows_wider_cols, 10_000);
    }

    #[test]
    fn derive_gmi_cut_preserves_zero_work_when_primary_succeeds() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let active_cuts = BTreeMap::new();
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 100,
                max_range: 1_000_000,
            },
        };
        let raw_rho = [(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5_f64)];
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 1.0,
        };
        let mut row_norms = BTreeMap::new();
        let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
        let cut = match gomory::derive::derive_gmi_cut(
            &ctx,
            cand,
            &raw_rho,
            &col_sides,
            &mut row_norms,
            &mut meter,
        ) {
            gomory::DeriveOutcome::Cut(c) => c,
            _ => panic!("primary cut"),
        };
        assert!(
            row_norms.is_empty(),
            "primary success must not inspect row norms"
        );
        assert!(cut.efficacy(&point) > 0.0);
        assert!(meter.work > 0);
    }

    #[test]
    fn gomory_does_not_double_count_restored_slack_row_premise() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let active_cuts = BTreeMap::new();
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 100,
                max_range: 1_000_000,
            },
        };
        let raw_rho = [(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5_f64)];
        let cand = gomory::CandidateRow {
            position_slot: 0,
            var: gomory_tableau::TableauVar::Column(x0),
            score: 1.0,
        };
        let mut row_norms = BTreeMap::new();
        let mut meter = gomory::GomoryMeter::new(u64::MAX, None);
        let cut = match gomory::derive::derive_gmi_cut(
            &ctx,
            cand,
            &raw_rho,
            &col_sides,
            &mut row_norms,
            &mut meter,
        ) {
            gomory::DeriveOutcome::Cut(c) => c,
            _ => panic!("cut"),
        };
        if let milp_model::kernel::cut_proof::ProofEvidence::Combined(comb) = &cut.proof().evidence
        {
            let r0_count = comb
                .rows
                .iter()
                .filter(|&&(rp, _)| {
                    matches!(
                        rp,
                        milp_model::kernel::cut_proof::RowPremise::Problem { constraint, .. }
                            if constraint == r0
                    )
                })
                .count();
            assert_eq!(
                r0_count, 1,
                "row premise r0 must appear exactly once: {:?}",
                comb.rows
            );
        } else {
            panic!("expected CombinedProof");
        }
    }

    #[test]
    fn mixed_density_99_short_plus_1m_dense_runs_short_candidates() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let x2 = b.add_integer(0, 10).expect("x2");
        let mut short_rows = Vec::with_capacity(99);
        for idx in 0_u32..99 {
            let r = b
                .add_linear_domain(
                    vec![(x0, 2), (x1, 2), (x2, 2)],
                    domain::Range::AtMost(5),
                    constraint::Origin::Model(constraint::Tag::new(idx)),
                )
                .expect("short row");
            short_rows.push(r);
        }
        // 1,000,000-nnz dense row using 1,000,000 columns.
        let mut dense_terms = Vec::with_capacity(1_000_000);
        dense_terms.push((x0, 1));
        for _ in 1..1_000_000 {
            let c = b.add_binary().expect("dense col");
            dense_terms.push((c, 1));
        }
        let dense_row = b
            .add_linear_domain(
                dense_terms,
                domain::Range::AtMost(500_000),
                constraint::Origin::Model(constraint::Tag::new(99)),
            )
            .expect("dense_row");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let mut point = vec![0.0_f64; prob.columns().len()];
        if let Some(p) = point.get_mut(x0.slot()) {
            *p = 2.5;
        }
        let budget = 10_000_u64;
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            budget,
            None,
        ));
        let active_cuts = BTreeMap::new();
        let mut col_statuses = vec![Some(basis::BasisStatus::Lower); prob.columns().len()];
        if let Some(s) = col_statuses.get_mut(x0.slot()) {
            *s = Some(basis::BasisStatus::Basic);
        }
        let row_statuses = vec![Some(basis::BasisStatus::Upper); 100];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 100,
                max_range: 1_000_000,
            },
        };
        let mut row_norms = BTreeMap::new();
        let mut meter = gomory::GomoryMeter::new(budget, None);
        let dense_outcome = gomory::derive::derive_gmi_cut(
            &ctx,
            gomory::CandidateRow {
                position_slot: 0,
                var: gomory_tableau::TableauVar::Column(x0),
                score: 2.0,
            },
            &[(gomory_tableau::TableauRowOrigin::Problem(dense_row), 0.5)],
            &col_sides,
            &mut row_norms,
            &mut meter,
        );
        assert!(matches!(
            dense_outcome,
            gomory::DeriveOutcome::SkippedBudget
        ));
        assert_eq!(meter.work, 0);

        let mut emitted = 0_usize;
        for (i, r) in short_rows.iter().copied().enumerate() {
            let out = gomory::derive::derive_gmi_cut(
                &ctx,
                gomory::CandidateRow {
                    position_slot: u32::try_from(i.saturating_add(1)).unwrap_or(0),
                    var: gomory_tableau::TableauVar::Column(x0),
                    score: 1.0,
                },
                &[(gomory_tableau::TableauRowOrigin::Problem(r), 0.5)],
                &col_sides,
                &mut row_norms,
                &mut meter,
            );
            let gomory::DeriveOutcome::Cut(cut) = out else {
                panic!("expected short row {i} to emit a cut");
            };
            assert!(cut.efficacy(&point) > 0.0);
            emitted = emitted.saturating_add(1);
        }
        assert_eq!(emitted, 99);
        assert!(meter.work < budget);
    }

    #[test]
    fn mixed_density_5000_short_plus_600k_dense_skips_dense_without_overrun() {
        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let x2 = b.add_integer(0, 10).expect("x2");
        let mut short_rows = Vec::with_capacity(5_000);
        for idx in 0_u32..5_000 {
            let r = b
                .add_linear_domain(
                    vec![(x0, 2), (x1, 2), (x2, 2)],
                    domain::Range::AtMost(5),
                    constraint::Origin::Model(constraint::Tag::new(idx)),
                )
                .expect("short row");
            short_rows.push(r);
        }
        let mut dense_terms = Vec::with_capacity(600_000);
        dense_terms.push((x0, 1));
        for _ in 1..600_000 {
            let c = b.add_binary().expect("dense col");
            dense_terms.push((c, 1));
        }
        let dense_row = b
            .add_linear_domain(
                dense_terms,
                domain::Range::AtMost(300_000),
                constraint::Origin::Model(constraint::Tag::new(5_000)),
            )
            .expect("dense_row");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let mut point = vec![0.0_f64; prob.columns().len()];
        if let Some(p) = point.get_mut(x0.slot()) {
            *p = 2.5;
        }
        let budget = 2_000_u64;
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            budget,
            None,
        ));
        let active_cuts = BTreeMap::new();
        let mut col_statuses = vec![Some(basis::BasisStatus::Lower); prob.columns().len()];
        if let Some(s) = col_statuses.get_mut(x0.slot()) {
            *s = Some(basis::BasisStatus::Basic);
        }
        let row_statuses = vec![Some(basis::BasisStatus::Upper); 5_001];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 100,
                max_range: 1_000_000,
            },
        };
        let mut row_norms = BTreeMap::new();
        let mut meter = gomory::GomoryMeter::new(budget, None);
        let dense_outcome = gomory::derive::derive_gmi_cut(
            &ctx,
            gomory::CandidateRow {
                position_slot: 0,
                var: gomory_tableau::TableauVar::Column(x0),
                score: 2.0,
            },
            &[(gomory_tableau::TableauRowOrigin::Problem(dense_row), 0.5)],
            &col_sides,
            &mut row_norms,
            &mut meter,
        );
        assert!(matches!(
            dense_outcome,
            gomory::DeriveOutcome::SkippedBudget
        ));
        assert_eq!(meter.work, 0);

        let mut emitted = 0_usize;
        for (i, r) in short_rows.iter().copied().enumerate() {
            match gomory::derive::derive_gmi_cut(
                &ctx,
                gomory::CandidateRow {
                    position_slot: u32::try_from(i).unwrap_or(0),
                    var: gomory_tableau::TableauVar::Column(x0),
                    score: 1.0,
                },
                &[(gomory_tableau::TableauRowOrigin::Problem(r), 0.5)],
                &col_sides,
                &mut row_norms,
                &mut meter,
            ) {
                gomory::DeriveOutcome::Cut(_) => emitted = emitted.saturating_add(1),
                gomory::DeriveOutcome::SkippedBudget => break,
                gomory::DeriveOutcome::NoCut | gomory::DeriveOutcome::Stopped => {}
            }
            if meter.work >= budget {
                break;
            }
        }
        assert!(emitted > 0);
        // Loop checks `meter.work >= budget` after each short row, so overshoot is at most one
        // small row (~50 ops).
        assert!(
            meter.work <= budget.saturating_add(128),
            "expected bounded completion near budget: work={} budget={budget}",
            meter.work
        );
    }

    #[test]
    fn check_step_stops_on_frame_expiry() {
        use milp_core::clock;

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let r0 = b
            .add_linear_domain(
                vec![(x0, 2), (x1, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .expect("r0");
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let point = [2.5_f64, 0.0_f64];
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        );
        let active_cuts = BTreeMap::new();
        let col_statuses = [
            Some(basis::BasisStatus::Basic),
            Some(basis::BasisStatus::Lower),
        ];
        let row_statuses = [Some(basis::BasisStatus::Upper)];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 100,
                max_range: 1_000_000,
            },
        };
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let cut_rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
        let stop_at = 10_u64;
        let mut frame = clk.push_stop_frame_sub_ticks(stop_at.saturating_mul(cut_rate));
        let mut meter = gomory::GomoryMeter::new(100, Some(frame.clock_mut()));
        let mut pending = stop_at - 1;
        assert!(!gomory::multipliers::check_step(
            &ctx,
            &mut meter,
            &mut pending
        ));
        assert_eq!(pending, 0);
        assert!(!meter.is_expired());
        pending = 1;
        assert!(gomory::multipliers::check_step(
            &ctx,
            &mut meter,
            &mut pending
        ));
        assert!(meter.is_expired());
        let _ = frame.finish();

        // Verify the row fixture itself produces a valid cut when unbounded.
        let cut = gomory::separate_explicit_row(
            &env,
            gomory_tableau::TableauVar::Column(x0),
            &[(gomory_tableau::TableauRowOrigin::Problem(r0), 0.5)],
            &col_statuses,
            &row_statuses,
            &[],
        );
        assert!(cut.is_some());
    }

    #[test]
    fn gomory_incremental_charge_aborts_on_stop_frame_and_preserves_prefix_determinism() {
        use milp_core::clock;

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let mut others = Vec::with_capacity(512);
        for _ in 0..512 {
            others.push(b.add_integer(0, 10).expect("xi"));
        }
        let mut rows = Vec::with_capacity(4);
        for tag in 0_u32..4 {
            let mut terms = Vec::with_capacity(513);
            terms.push((x0, 2));
            for &c in &others {
                terms.push((c, 2));
            }
            rows.push(
                b.add_linear_domain(
                    terms,
                    domain::Range::AtMost(5),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .expect("row"),
            );
        }
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let col_sides = exact::read_col_bound_sides(&prob);
        let row_sides = exact::read_row_bound_sides(&prob);
        let mut point = vec![0.0_f64; prob.columns().len()];
        if let Some(p) = point.get_mut(x0.slot()) {
            *p = 2.5;
        }
        let planning_budget = 500_000_u64;
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &point),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            planning_budget,
            None,
        ));
        let active_cuts = BTreeMap::new();
        let mut col_statuses = vec![Some(basis::BasisStatus::Lower); prob.columns().len()];
        if let Some(s) = col_statuses.get_mut(x0.slot()) {
            *s = Some(basis::BasisStatus::Basic);
        }
        let row_statuses = vec![Some(basis::BasisStatus::Upper); rows.len()];
        let ctx = gomory_tableau::GomoryContext {
            env: &env,
            statuses: gomory_tableau::TableauStatuses {
                active_cuts: &active_cuts,
                col_statuses: &col_statuses,
                row_statuses: &row_statuses,
            },
            limits: gomory_tableau::GomoryLimits {
                away_rhs: 1e-2,
                min_eff: 1e-6,
                max_support: 1_000,
                max_range: 1_000_000,
            },
        };

        let run_with_stop = |stop_raw_ops: u64| {
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let cut_rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
            let mut frame = clk.push_stop_frame_sub_ticks(stop_raw_ops.saturating_mul(cut_rate));
            let mut meter = gomory::GomoryMeter::new(planning_budget, Some(frame.clock_mut()));
            let mut row_norms = BTreeMap::new();
            let mut emitted = Vec::new();
            let mut stopped = false;
            for (idx, &r) in rows.iter().enumerate() {
                match gomory::derive::derive_gmi_cut(
                    &ctx,
                    gomory::CandidateRow {
                        position_slot: u32::try_from(idx).unwrap_or(0),
                        var: gomory_tableau::TableauVar::Column(x0),
                        score: 1.0,
                    },
                    &[(gomory_tableau::TableauRowOrigin::Problem(r), 0.5)],
                    &col_sides,
                    &mut row_norms,
                    &mut meter,
                ) {
                    gomory::DeriveOutcome::Cut(c) => emitted.push(*c),
                    gomory::DeriveOutcome::Stopped => {
                        stopped = true;
                        break;
                    }
                    gomory::DeriveOutcome::NoCut | gomory::DeriveOutcome::SkippedBudget => {}
                }
            }
            let work = meter.work;
            let recorded = frame.clock_mut().family_count(clock::CounterFamily::Cut);
            let _ = frame.finish();
            (emitted, work, recorded, stopped)
        };

        let (cuts_full, work_full, rec_full, stopped_full) = run_with_stop(1_000_000);
        assert!(!stopped_full);
        assert_eq!(work_full, rec_full);
        assert_eq!(cuts_full.len(), rows.len());
        let one_cand_cost = work_full / u64::try_from(rows.len()).unwrap_or(1);

        // Tight stop expires mid-candidate with prompt abort and exact incremental charging.
        let (cuts_tight, work_tight, rec_tight, stopped_tight) = run_with_stop(300);
        assert!(stopped_tight);
        assert_eq!(work_tight, rec_tight);
        assert!(work_tight < 1_000, "got {work_tight}");
        assert!(cuts_tight.is_empty());

        // Non-vacuous stops strictly above one candidate: stopped runs emit non-empty prefixes,
        // and doubling L preserves the exact prefix (including discarding mid-candidate work).
        let stop_l = one_cand_cost
            .saturating_mul(2)
            .saturating_sub(one_cand_cost / 10);
        let (cuts_l, work_l, rec_l, stopped_l) = run_with_stop(stop_l);
        assert!(stopped_l, "expected stop mid-way through second candidate");
        assert_eq!(work_l, rec_l);
        assert!(
            !cuts_l.is_empty() && cuts_l.len() < cuts_full.len(),
            "expected non-empty strict prefix at L={stop_l}, got {} of {}",
            cuts_l.len(),
            cuts_full.len()
        );
        assert_eq!(cuts_l.len(), 1, "in-progress candidate 2 must be discarded");
        assert_eq!(cuts_full.get(..cuts_l.len()), Some(cuts_l.as_slice()));

        let (cuts_2l, work_2l, rec_2l, stopped_2l) = run_with_stop(stop_l.saturating_mul(2));
        assert!(stopped_2l);
        assert_eq!(work_2l, rec_2l);
        assert!(cuts_2l.len() > cuts_l.len());
        assert_eq!(cuts_2l.get(..cuts_l.len()), Some(cuts_l.as_slice()));
        assert_eq!(cuts_full.get(..cuts_2l.len()), Some(cuts_2l.as_slice()));
    }

    #[test]
    fn separate_session_clocked_records_incrementally_and_honors_stop_frame() {
        use milp_core::clock;
        use milp_model::lp_bridge::session;
        use milp_model::policy;

        use crate::separator::{self, CutSeparator as _};

        let mut b = builder::Builder::new();
        let x0 = b.add_integer(0, 10).expect("x0");
        let x1 = b.add_integer(0, 10).expect("x1");
        let x2 = b.add_integer(0, 10).expect("x2");
        for (tag, a, c) in [(0_u32, x0, x1), (1_u32, x0, x2), (2_u32, x1, x2)] {
            b.add_linear_domain(
                vec![(a, 2), (c, 2)],
                domain::Range::AtMost(5),
                constraint::Origin::Model(constraint::Tag::new(tag)),
            )
            .expect("row");
        }
        b.add_level(
            objective::Sense::Maximize,
            [(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
        let mut lp_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let req = session::LpRequest::from_policy(&lp_pol);
        let outcome = lp.solve(req, None, &mut lp_clk).expect("solve");
        let session::LpOutcome::Optimal { primal, .. } = outcome else {
            panic!("expected Optimal LP, got {outcome:?}");
        };
        let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
        let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &primal),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            100_000,
            None,
        ));
        let mapping = gomory::TableauRowMapping::empty();

        // Direct `separate_session_clocked` run with exact incremental clock accounting.
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let cut_rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
        let before = clk.family_count(clock::CounterFamily::Cut);
        let mut full_frame = clk.push_stop_frame_sub_ticks(1_000_000_u64.saturating_mul(cut_rate));
        let full_res =
            gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(full_frame.clock_mut()));
        let recorded = full_frame
            .clock_mut()
            .family_count(clock::CounterFamily::Cut)
            .saturating_sub(before);
        let _ = full_frame.finish();
        assert!(!full_res.cuts.is_empty(), "expected fractional LP cuts");
        assert!(full_res.work > 0);
        assert_eq!(recorded, full_res.work);

        // Tight stop frame aborts promptly with exact incremental recording and prefix parity.
        let before_tight = clk.family_count(clock::CounterFamily::Cut);
        let mut tight_frame = clk.push_stop_frame_sub_ticks(cut_rate);
        let tight_res = gomory::separate_session_clocked(
            &mut lp,
            &mapping,
            &env,
            Some(tight_frame.clock_mut()),
        );
        let tight_recorded = tight_frame
            .clock_mut()
            .family_count(clock::CounterFamily::Cut)
            .saturating_sub(before_tight);
        let _ = tight_frame.finish();
        assert_eq!(tight_recorded, tight_res.work);
        assert!(tight_res.work < full_res.work);
        assert_eq!(
            full_res.cuts.get(..tight_res.cuts.len()),
            Some(tight_res.cuts.as_slice())
        );

        // Through `GomorySeparator::separate`: exact single-charged work accounting.
        let sep = separator::GomorySeparator;
        let mut sep_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut budget =
            separator::CutPassBudget::new(16, 4_096, 100_000_u64.saturating_mul(cut_rate));
        let mut sink = separator::CandidateSink::new(policy::CertifiedMode::Off, prob.validity());
        let mut tab = crate::control::round::TableauInput {
            session: &mut lp,
            mapping: &mapping,
        };
        let mut view = separator::SeparatorView::new(&env, separate::BaseSlices::default())
            .with_tableau(Some(&mut tab));
        let sep_out = sep
            .separate(&mut view, &mut budget, &mut sink, &mut sep_clk)
            .expect("GomorySeparator::separate");
        let sep_recorded = sep_clk.family_count(clock::CounterFamily::Cut);
        assert!(sep_out.emitted_cuts > 0);
        assert_eq!(sep_out.raw_work, sep_recorded);
        assert_eq!(
            sep_out.work_sub_ticks,
            sep_clk
                .weights()
                .charge_for(clock::CounterFamily::Cut, sep_out.raw_work)
        );

        // Mid-run stop frame through `GomorySeparator::separate`: partial work, non-empty prefix.
        let mid_limit = (full_res.work / 2).max(1).saturating_mul(cut_rate);
        let mut mid_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut mid_frame = mid_clk.push_stop_frame_sub_ticks(mid_limit);
        let mut mid_budget =
            separator::CutPassBudget::new(16, 4_096, 100_000_u64.saturating_mul(cut_rate));
        let mut mid_sink =
            separator::CandidateSink::new(policy::CertifiedMode::Off, prob.validity());
        let mut mid_tab = crate::control::round::TableauInput {
            session: &mut lp,
            mapping: &mapping,
        };
        let mut mid_view = separator::SeparatorView::new(&env, separate::BaseSlices::default())
            .with_tableau(Some(&mut mid_tab));
        let mid_out = sep
            .separate(
                &mut mid_view,
                &mut mid_budget,
                &mut mid_sink,
                mid_frame.clock_mut(),
            )
            .expect("GomorySeparator::separate mid-stop");
        let mid_recorded = mid_frame
            .clock_mut()
            .family_count(clock::CounterFamily::Cut);
        let _ = mid_frame.finish();
        assert_eq!(mid_out.raw_work, mid_recorded);
        assert!(mid_out.raw_work < full_res.work);
        assert!(
            mid_out.emitted_cuts > 0 && mid_out.emitted_cuts <= sep_out.emitted_cuts,
            "expected non-empty prefix through driver, got {} of {}",
            mid_out.emitted_cuts,
            sep_out.emitted_cuts
        );
    }

    #[test]
    fn gomory_reserves_derive_slice_when_budget_frame_is_smaller_than_env_budget() {
        use milp_core::clock;
        use milp_model::lp_bridge::session;
        use milp_model::policy;

        // Four disjoint 11-cycles: every variable sits at 1.25 with an 11-entry B^{-1} row,
        // so inverting all 44 candidates exhausts a tight 600-op frame before derive runs unless
        // inv_budget is clamped to the enclosing BudgetFrame.
        let blocks = 4_usize;
        let cycle = 11_usize;
        let mut b = builder::Builder::new();
        let mut vars = Vec::with_capacity(blocks * cycle);
        for _ in 0..(blocks * cycle) {
            vars.push(b.add_integer(0, 10).expect("xi"));
        }
        let mut tag = 0_u32;
        for blk in 0..blocks {
            let base = blk * cycle;
            for i in 0..cycle {
                let Some(&v0) = vars.get(base + i) else {
                    continue;
                };
                let Some(&v1) = vars.get(base + (i + 1) % cycle) else {
                    continue;
                };
                b.add_linear_domain(
                    vec![(v0, 2), (v1, 2)],
                    domain::Range::AtMost(5),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .expect("row");
                tag = tag.saturating_add(1);
            }
        }
        let obj_terms: Vec<_> = vars.iter().map(|&v| (v, 1)).collect();
        b.add_level(
            objective::Sense::Maximize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let st = structure::Structure::new();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
        let mut lp_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let outcome = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut lp_clk)
            .expect("solve");
        let session::LpOutcome::Optimal { primal, .. } = outcome else {
            panic!("expected Optimal LP, got {outcome:?}");
        };
        let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
        let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
        // Deliberately larger than the enclosing BudgetFrame so clamping must kick in.
        let env_budget = 100_000_u64;
        let env = separate::SeparationEnv::new(
            separate::ModelContext::new(&prob, &st),
            separate::RelaxationState::new(&col_sides, &row_sides, &primal),
            separate::SeparationScope::root(prob.validity(), objective::LevelId::new(0)),
        )
        .with_control(separate::PassControl::new(
            crate::settings::CutSettings::default(),
            env_budget,
            None,
        ));
        let mapping = gomory::TableauRowMapping::empty();

        let mut full_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let full_res =
            gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(&mut full_clk));
        assert!(full_res.cuts.len() >= 4, "expected many cuts on fixture");

        // Tight BudgetFrame strictly smaller than env_budget and smaller than full_res.work.
        // Without clamping header_budget/inv_budget, inverse_row consumes all 600 ops and emits 0.
        let cut_rate = u64::from(full_clk.weights().rate(clock::CounterFamily::Cut)).max(1);
        let frame_ops = 600_u64;
        assert!(frame_ops < env_budget && frame_ops < full_res.work);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame_sub_ticks(frame_ops.saturating_mul(cut_rate));
        let bounded_res =
            gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(frame.clock_mut()));
        let _ = frame.finish();
        assert!(
            !bounded_res.cuts.is_empty(),
            "expected Gomory to emit cuts under tight BudgetFrame ({frame_ops} ops < {env_budget}); \
             got 0 cuts with work={}",
            bounded_res.work
        );
        assert_eq!(
            full_res.cuts.get(..bounded_res.cuts.len()),
            Some(bounded_res.cuts.as_slice())
        );
        assert!(bounded_res.work < full_res.work);
    }

    // How a sweep cap limits one session pass, all in raw cut operations.
    #[derive(Clone, Copy, Debug)]
    enum CapKind {
        // Stop frame derived from an outer limit, invisible to planning.
        Stop,
        // Enclosing budget frame that sizes the scan and inversion slices.
        Frame,
        // The pass's own budget, with no clock attached.
        Pass,
    }

    // Two disjoint odd cycles over general integers whose rows leave every variable fractional,
    // plus every feasible integer point.
    fn odd_cycles_with_points() -> (problem::Problem, Vec<Vec<i64>>) {
        let prob = milp_testkit::test_model! {
            vars: {
                x0: int(0, 3), x1: int(0, 3), x2: int(0, 3),
                y0: int(0, 3), y1: int(0, 3), y2: int(0, 3),
            },
            rows: [
                [(x0, 2), (x1, 2)] <= 5,
                [(x1, 2), (x2, 2)] <= 5,
                [(x0, 2), (x2, 2)] <= 5,
                [(y0, 2), (y1, 2)] <= 3,
                [(y1, 2), (y2, 2)] <= 3,
                [(y0, 2), (y2, 2)] <= 3,
            ],
            obj: max [(x0, 1), (x1, 1), (x2, 1), (y0, 1), (y1, 1), (y2, 1)],
        };
        let points = (0..4_i64.pow(6))
            .map(|code| (0..6_u32).map(|i| code / 4_i64.pow(i) % 4).collect())
            .filter(|p: &Vec<i64>| {
                p.chunks(3).zip([5, 3]).all(|(cycle, cap)| {
                    let sum: i64 = cycle.iter().sum();
                    cycle.iter().all(|skipped| 2 * (sum - skipped) <= cap)
                })
            })
            .collect();
        (prob, points)
    }

    #[test]
    fn budget_sweep_keeps_every_cut_valid_and_every_slice_within_its_cap() {
        let (prob, points) = odd_cycles_with_points();
        assert!(!points.is_empty());
        let st = structure::Structure::new();
        let lp_pol = policy::LpBridgePolicy::default();
        let mut lp = session::LpSession::from_problem(&prob, lp_pol).expect("lp");
        let mut lp_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let session::LpOutcome::Optimal { primal, .. } = lp
            .solve(session::LpRequest::from_policy(&lp_pol), None, &mut lp_clk)
            .expect("solve")
        else {
            panic!("the relaxation is feasible and bounded");
        };
        let col_sides = exact::read_session_col_bound_sides(&prob, &lp);
        let row_sides = exact::read_session_row_bound_sides(&prob, &lp);
        let relaxation = separate::RelaxationState::new(&col_sides, &row_sides, &primal);
        let mapping = gomory::TableauRowMapping::empty();

        let mut pass = |kind: CapKind, cap: u64| {
            let pass_budget = match kind {
                CapKind::Pass => cap,
                CapKind::Stop | CapKind::Frame => 100_000,
            };
            let env =
                odd_cycle_env(&prob, &st, relaxation, settings::GomoryScope::Level).with_control(
                    separate::PassControl::new(settings::CutSettings::default(), pass_budget, None),
                );
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let rate = u64::from(clk.weights().rate(clock::CounterFamily::Cut)).max(1);
            let limit = cap.saturating_mul(rate);
            let mut frame = match kind {
                CapKind::Stop => clk.push_stop_frame_sub_ticks(limit),
                CapKind::Frame => clk.push_frame_sub_ticks(limit),
                CapKind::Pass => clk.push_stop_frame_sub_ticks(u64::MAX),
            };
            let res =
                gomory::separate_session_clocked(&mut lp, &mapping, &env, Some(frame.clock_mut()));
            assert_eq!(
                frame.clock_mut().family_count(clock::CounterFamily::Cut),
                res.work,
                "{kind:?} at {cap} hides work from the clock"
            );
            res
        };

        let full = pass(CapKind::Stop, u64::MAX / 4);
        assert!(full.cuts.len() >= 4, "{}", full.cuts.len());
        // Work by which each cut was finished. A spent pass budget returns right after the
        // candidate in hand, so these stamps come from outside the stop-frame runs they judge. A
        // frame expires once work reaches its cap, hence the extra op.
        let mut finished = vec![0_u64; full.cuts.len()];
        for cap in 1..=full.work {
            let res = pass(CapKind::Pass, cap);
            if let Some(stamp) = res
                .cuts
                .len()
                .checked_sub(1)
                .and_then(|i| finished.get_mut(i))
            {
                *stamp = (*stamp).max(res.work + 1);
            }
        }
        assert!(
            finished.is_sorted_by(|a, b| 0 < *a && a < b),
            "{finished:?}"
        );

        // Longest uninterruptible charge: one `B^{-1}` row over the six rows, at two ops an entry.
        let step = 2 * u64::try_from(row_sides.len()).expect("rows");
        let per_cut = full.work / u64::try_from(full.cuts.len()).expect("cuts");
        let verify = |cap: u64, slack: u64, res: &separate::SeparationResult| {
            assert!(
                res.work <= cap.saturating_add(slack),
                "{} past {cap}",
                res.work
            );
            assert!(full.cuts.starts_with(&res.cuts), "cap {cap}");
            for cut in &res.cuts {
                for point in &points {
                    let activity = cut
                        .terms()
                        .iter()
                        .map(|&(col, coeff)| {
                            let value = point.get(col.slot()).copied().expect("coordinate");
                            number::Rational::from(coeff) * number::Rational::from(value)
                        })
                        .fold(number::Rational::zero(), |sum, term| sum + term);
                    assert!(
                        activity <= number::Rational::from(cut.upper()),
                        "cap {cap}: {cut:?} cuts off {point:?}"
                    );
                }
            }
        };

        let compared = milp_testkit::sweep_budget_contract(
            &milp_testkit::BUDGET_SWEEP,
            |cap| pass(CapKind::Stop, cap),
            |cap, res| verify(cap, step, res),
            |res| finished.iter().copied().zip(res.cuts.clone()).collect(),
        );
        assert!(compared > full.cuts.len(), "{compared}");
        // Budget frames and pass budgets size the slices, so only soundness carries across caps. A
        // spent pass budget still finishes the candidate in hand.
        for (kind, slack) in [(CapKind::Frame, step), (CapKind::Pass, step + per_cut)] {
            let compared = milp_testkit::sweep_budget_contract(
                &milp_testkit::BUDGET_SWEEP,
                |cap| pass(kind, cap),
                |cap, res| verify(cap, slack, res),
                |_| Vec::<(u64, ())>::new(),
            );
            assert_eq!(compared, 0);
        }
    }
}
