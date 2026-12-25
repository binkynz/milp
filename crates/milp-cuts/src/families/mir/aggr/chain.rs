//! Degree-2 conservation equality chain index and endpoint matching.

use std::collections::BTreeMap;

use milp_core::domain;
use milp_core::problem::{column, constraint};
use milp_core::space::validity;
use milp_model::kernel::cut_proof as cp;

use super::{cutset, surrogate, telescope};
use crate::{control as scheduler, env as separate};

#[derive(Clone, Copy)]
pub(super) struct EqPair {
    pub(super) upper_idx: usize,
    pub(super) lower_idx: usize,
}

#[derive(Clone, Copy)]
pub(super) struct ContOcc {
    pub(super) eq_idx: usize,
    pub(super) coeff_in_upper: i128,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RowTightness {
    Tight,
    Slack,
}

/// Equality rows and the continuous columns linking them, swept once for every collector.
#[derive(Clone)]
pub(super) struct EqualityIndex {
    pub(super) pairs: Vec<EqPair>,
    pub(super) cont_occ: BTreeMap<column::Id, Vec<ContOcc>>,
    pub(super) tight: Vec<RowTightness>,
    /// Continuous columns of each equality, with their upper-form coefficients.
    conts: Vec<Vec<(column::Id, i128)>>,
}

pub(super) struct ChainIndex<'a> {
    pub(super) bases: separate::BaseSlices<'a>,
    pub(super) eq_pairs: &'a [EqPair],
    pub(super) cont_occ: &'a BTreeMap<column::Id, Vec<ContOcc>>,
    pub(super) eq_tight: &'a [RowTightness],
    pub(super) nonzero_obj: Option<&'a [bool]>,
}

#[derive(Clone, Copy)]
pub(super) struct EndpointSub {
    pub(super) col: column::Id,
    pub(super) coeff: i128,
    pub(super) side: domain::Side,
    pub(super) bound: i64,
}

#[derive(Clone, Copy)]
pub(super) struct StartSeed {
    pub(super) eq_idx: usize,
    pub(super) base_idx: usize,
    pub(super) endpoint: Option<(column::Id, domain::Side, i64)>,
    pub(super) link_col: column::Id,
}

pub(super) struct ChainState<'a> {
    pub(super) terms: &'a BTreeMap<column::Id, i128>,
    pub(super) upper: i128,
    pub(super) rows: &'a [(cp::RowPremise, i128)],
    pub(super) validity: validity::Validity,
}

pub(super) type ChainCandidateKey = (Vec<(column::Id, i128)>, i128);
pub(super) type ChainCandidateMap =
    BTreeMap<ChainCandidateKey, (f64, usize, separate::BaseInequality)>;

/// Side of the original rows on which row-based families read the conservation rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement {
    Ahead,
    /// Node sets can outnumber the original rows and would spend the budget of every family that
    /// reads them first.
    Behind,
}

/// Output of a budgeted degree-2 conservation-chain telescoping scan.
pub(crate) struct ConservationChainResult {
    pub(crate) bases: Vec<separate::BaseInequality>,
    pub(crate) presence: Option<scheduler::ConservationPresence>,
    pub(crate) placement: Placement,
}

/// Collects telescoped conservation chains, then surrogate capacity rows, then node-set rows.
pub(crate) fn collect_conservation_chain_bases(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    work: &mut u64,
    budget: u64,
) -> ConservationChainResult {
    let index = EqualityIndex::build(env, bases, work, budget);
    let mut found = collect_chain_bases(env, bases, index.as_ref(), work, budget);
    let surrogate = surrogate::collect_surrogate_bases(env, bases, work, budget);
    let cutset = index.as_ref().map_or_else(
        || ConservationChainResult {
            bases: Vec::new(),
            presence: None,
            placement: Placement::Ahead,
        },
        |index| cutset::collect_cutset_bases(env, bases, index, work, budget),
    );
    found.placement = cutset.placement;
    for more in [surrogate, cutset] {
        found.bases.extend(more.bases);
        found.presence = match (found.presence, more.presence) {
            (Some(scheduler::ConservationPresence::Absent), other) => other,
            (known, None | Some(scheduler::ConservationPresence::Absent)) => known,
            (_, present) => present,
        };
    }

    found
}

/// Pairs the two directions of every equality row, or returns `None` once the budget is spent.
fn collect_equality_pairs(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    work: &mut u64,
    budget: u64,
) -> Option<Vec<EqPair>> {
    let mut by_cid: BTreeMap<constraint::Id, (Option<usize>, Option<usize>)> = BTreeMap::new();
    for (base_idx, base) in bases.iter().enumerate() {
        if base_idx.is_multiple_of(8) {
            if *work >= budget || env.is_cancelled() {
                return None;
            }
            *work = work.saturating_add(1);
        }
        let [
            (
                cp::RowPremise::Problem {
                    constraint: cid,
                    side,
                    divisor: 1,
                    ..
                },
                1,
            ),
        ] = base.rows.as_slice()
        else {
            continue;
        };
        let Some(rs) = env.relaxation.row_sides.get(cid.slot()) else {
            continue;
        };
        let (Some(lo), Some(hi)) = (rs.exact_lower(), rs.exact_upper()) else {
            continue;
        };
        if lo != hi {
            continue;
        }
        let slot = by_cid.entry(*cid).or_insert((None, None));
        match side {
            domain::Side::Upper => {
                if slot.0.is_none() {
                    slot.0 = Some(base_idx);
                }
            }
            domain::Side::Lower => {
                if slot.1.is_none() {
                    slot.1 = Some(base_idx);
                }
            }
        }
    }

    (*work < budget && !env.is_cancelled()).then(|| {
        by_cid
            .into_values()
            .filter_map(|(u, l)| {
                let upper_idx = u?;
                let lower_idx = l?;
                let upper_base = bases.get(upper_idx)?;
                let lower_base = bases.get(lower_idx)?;
                // Verify the two stored base derivations are exact negations of each other;
                // session-tightened `row_sides` can otherwise make a ranged row appear equal
                // while `upper_base` and `lower_base` still carry distinct original bounds.
                if upper_base.derivation.upper().checked_neg()
                    != Some(lower_base.derivation.upper())
                {
                    return None;
                }
                Some(EqPair {
                    upper_idx,
                    lower_idx,
                })
            })
            .collect()
    })
}

impl EqualityIndex {
    // Returns `None` once the budget is spent.
    pub(super) fn build(
        env: &separate::SeparationEnv<'_>,
        bases: separate::BaseSlices<'_>,
        work: &mut u64,
        budget: u64,
    ) -> Option<Self> {
        let mut pairs = collect_equality_pairs(env, bases, work, budget)?;
        if pairs.len() < 2 {
            pairs.clear();
        }
        let mut cont_occ: BTreeMap<column::Id, Vec<ContOcc>> = BTreeMap::new();
        let mut eq_tight = vec![RowTightness::Slack; pairs.len()];
        let mut eq_conts: Vec<Vec<(column::Id, i128)>> = vec![Vec::new(); pairs.len()];

        for (eq_idx, pair) in pairs.iter().enumerate() {
            if *work >= budget || env.is_cancelled() {
                break;
            }
            let Some(upper_base) = bases.get(pair.upper_idx) else {
                continue;
            };
            *work = work.saturating_add(
                u64::try_from(upper_base.derivation.len())
                    .unwrap_or(1)
                    .div_ceil(4)
                    .max(1),
            );
            let mut act = 0.0_f64;
            let mut row_cont = Vec::new();
            for (col, coeff) in upper_base.derivation.terms() {
                let val = env.relaxation.value(col);
                act += (coeff as f64) * val;
                if is_continuous_col(env, col) {
                    row_cont.push((col, coeff));
                    cont_occ.entry(col).or_default().push(ContOcc {
                        eq_idx,
                        coeff_in_upper: coeff,
                    });
                }
            }
            let is_tight = act.is_finite()
                && ((upper_base.derivation.upper() as f64) - act).abs() <= super::TIGHT_SLACK;
            if let Some(slot) = eq_tight.get_mut(eq_idx) {
                *slot = if is_tight {
                    RowTightness::Tight
                } else {
                    RowTightness::Slack
                };
            }
            if let Some(slot) = eq_conts.get_mut(eq_idx) {
                *slot = row_cont;
            }
        }

        (*work < budget && !env.is_cancelled()).then_some(Self {
            pairs,
            cont_occ,
            tight: eq_tight,
            conts: eq_conts,
        })
    }

    // Drops integer columns that carry an objective coefficient.
    fn without_costed_integers(
        &self,
        env: &separate::SeparationEnv<'_>,
        nonzero_obj: &[bool],
    ) -> Self {
        let is_kept = |col| !is_nonzero_obj_integer(env, nonzero_obj, col);
        let mut kept = self.clone();
        kept.cont_occ.retain(|&col, _| is_kept(col));
        for row in &mut kept.conts {
            row.retain(|&(col, _)| is_kept(col));
        }

        kept
    }
}

/// Telescopes degree-2 continuous (and zero-cost implied-integer) conservation equality chains
/// whose endpoints sit at finite bounds (or close cyclically) into tight pure-integer
/// [`separate::BaseInequality`] rows.
fn collect_chain_bases(
    env: &separate::SeparationEnv<'_>,
    bases: separate::BaseSlices<'_>,
    index: Option<&EqualityIndex>,
    work: &mut u64,
    budget: u64,
) -> ConservationChainResult {
    let empty_with = |presence: Option<scheduler::ConservationPresence>| ConservationChainResult {
        bases: Vec::new(),
        presence,
        placement: Placement::Ahead,
    };
    if bases.len() < 2 {
        return empty_with(Some(scheduler::ConservationPresence::Absent));
    }
    let Some(index) = index else {
        return empty_with(None);
    };
    let has_deg2_int = index.cont_occ.iter().any(|(&col, occ)| {
        occ.len() == 2
            && env
                .model
                .problem
                .columns()
                .get(col)
                .is_some_and(|c| c.integrality() != column::Integrality::Continuous)
    });
    let filtered;
    let (index, nonzero_obj_vec) = if has_deg2_int {
        let nonzero = collect_nonzero_objective_cols(env, work);
        if *work >= budget || env.is_cancelled() {
            return empty_with(None);
        }
        filtered = index.without_costed_integers(env, &nonzero);
        (&filtered, Some(nonzero))
    } else {
        (index, None)
    };
    if !index.cont_occ.values().any(|occ| occ.len() == 2) {
        return empty_with(Some(scheduler::ConservationPresence::Absent));
    }

    let chain_idx = ChainIndex {
        bases,
        eq_pairs: &index.pairs,
        cont_occ: &index.cont_occ,
        eq_tight: &index.tight,
        nonzero_obj: nonzero_obj_vec.as_deref(),
    };
    let mut candidates: ChainCandidateMap = BTreeMap::new();

    for (start_eq, pair) in index.pairs.iter().enumerate() {
        if *work >= budget || env.is_cancelled() {
            break;
        }
        if index.tight.get(start_eq).copied() != Some(RowTightness::Tight) {
            continue;
        }
        let Some(row_cont) = index.conts.get(start_eq) else {
            continue;
        };
        match row_cont.as_slice() {
            [(c0, a0), (c1, a1)] => {
                for &((z_start, a_start), (z_link, _)) in
                    &[((*c0, *a0), (*c1, *a1)), ((*c1, *a1), (*c0, *a0))]
                {
                    if *work >= budget || env.is_cancelled() {
                        break;
                    }
                    if !index
                        .cont_occ
                        .get(&z_link)
                        .is_some_and(|occ| occ.len() == 2)
                    {
                        continue;
                    }
                    for (side, bound) in matching_endpoint_bounds(env, z_start) {
                        if *work >= budget || env.is_cancelled() {
                            break;
                        }
                        let use_upper = (side == domain::Side::Lower) == (a_start > 0);
                        let base_idx = if use_upper {
                            pair.upper_idx
                        } else {
                            pair.lower_idx
                        };
                        telescope::telescope_from_start(
                            env,
                            &chain_idx,
                            StartSeed {
                                eq_idx: start_eq,
                                base_idx,
                                endpoint: Some((z_start, side, bound)),
                                link_col: z_link,
                            },
                            work,
                            budget,
                            &mut candidates,
                        );
                    }
                }
            }
            [(z_link, _)] => {
                if !index.cont_occ.get(z_link).is_some_and(|occ| occ.len() == 2) {
                    continue;
                }
                for base_idx in [pair.upper_idx, pair.lower_idx] {
                    if *work >= budget || env.is_cancelled() {
                        break;
                    }
                    telescope::telescope_from_start(
                        env,
                        &chain_idx,
                        StartSeed {
                            eq_idx: start_eq,
                            base_idx,
                            endpoint: None,
                            link_col: *z_link,
                        },
                        work,
                        budget,
                        &mut candidates,
                    );
                }
            }
            _ => {}
        }
    }

    let mut sorted: Vec<(f64, usize, usize, separate::BaseInequality)> = candidates
        .into_values()
        .enumerate()
        .map(|(idx, (slack, row_len, base))| (slack, base.derivation.len(), row_len + idx, base))
        .collect();
    sorted.sort_by(|l, r| {
        l.0.total_cmp(&r.0)
            .then_with(|| l.1.cmp(&r.1))
            .then_with(|| l.2.cmp(&r.2))
    });
    ConservationChainResult {
        bases: sorted.into_iter().map(|(_, _, _, base)| base).collect(),
        presence: Some(scheduler::ConservationPresence::Present),
        placement: Placement::Ahead,
    }
}

fn collect_nonzero_objective_cols(env: &separate::SeparationEnv<'_>, work: &mut u64) -> Vec<bool> {
    let mut nonzero = vec![false; env.model.problem.columns().len()];
    for obj in env.model.problem.objectives().objectives() {
        let terms = obj.terms();
        *work = work.saturating_add(u64::try_from(terms.len()).unwrap_or(0).div_ceil(8).max(1));
        for &(col, coeff) in terms {
            if coeff != 0
                && let Some(slot) = nonzero.get_mut(col.slot())
            {
                *slot = true;
            }
        }
    }
    nonzero
}

pub(super) fn is_nonzero_obj_integer(
    env: &separate::SeparationEnv<'_>,
    nonzero_obj: &[bool],
    col: column::Id,
) -> bool {
    let Some(c) = env.model.problem.columns().get(col) else {
        return false;
    };
    c.integrality() != column::Integrality::Continuous
        && nonzero_obj.get(col.slot()).copied().unwrap_or(false)
}

pub(super) fn is_linking_col(
    env: &separate::SeparationEnv<'_>,
    nonzero_obj: Option<&[bool]>,
    col: column::Id,
) -> bool {
    is_continuous_col(env, col)
        && !nonzero_obj.is_some_and(|flags| is_nonzero_obj_integer(env, flags, col))
}

pub(super) fn is_continuous_col(env: &separate::SeparationEnv<'_>, col: column::Id) -> bool {
    let Some(c) = env.model.problem.columns().get(col) else {
        return false;
    };
    if c.integrality() == column::Integrality::Continuous {
        return true;
    }
    // Presolve upgrades integer-coefficient conservation variables to `Integer` via implied
    // integrality; treat non-binary general integer linking variables identically when they
    // are not binary `{0, 1}`.
    !separate::is_binary_column(env.model.problem, env.relaxation.col_sides, col)
}

fn is_near_lower(val: f64, lo: i64) -> bool {
    let lo_f = lo as f64;
    val.is_finite() && val >= lo_f - super::BOUND_VIOL_TOL && (val - lo_f) <= super::BOUND_DIST_EPS
}

fn is_near_upper(val: f64, hi: i64) -> bool {
    let hi_f = hi as f64;
    val.is_finite() && val <= hi_f + super::BOUND_VIOL_TOL && (hi_f - val) <= super::BOUND_DIST_EPS
}

fn matching_endpoint_bounds(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
) -> Vec<(domain::Side, i64)> {
    let mut out = Vec::with_capacity(2);
    let Some(sides) = env.relaxation.col_sides.get(col.slot()) else {
        return out;
    };
    let val = env.relaxation.value(col);
    if let Some(lo) = sides.exact_lower()
        && is_near_lower(val, lo)
    {
        out.push((domain::Side::Lower, lo));
    }
    if let Some(hi) = sides.exact_upper()
        && is_near_upper(val, hi)
    {
        out.push((domain::Side::Upper, hi));
    }
    out
}

pub(super) fn matching_bound_for_coeff(
    env: &separate::SeparationEnv<'_>,
    col: column::Id,
    coeff: i128,
) -> Option<(domain::Side, i64)> {
    let sides = env.relaxation.col_sides.get(col.slot())?;
    let val = env.relaxation.value(col);
    if coeff > 0 {
        let lo = sides.exact_lower()?;
        is_near_lower(val, lo).then_some((domain::Side::Lower, lo))
    } else if coeff < 0 {
        let hi = sides.exact_upper()?;
        is_near_upper(val, hi).then_some((domain::Side::Upper, hi))
    } else {
        None
    }
}
