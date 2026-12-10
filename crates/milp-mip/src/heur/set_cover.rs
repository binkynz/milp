//! Balas-Carrera dynamic Lagrangian primal heuristic for set-covering,
//! set-partitioning, and VUB-projected binary subproblems.
//!
//! Follows Balas and Carrera (1996), *A Dynamic Subgradient-Based Branch-and-Bound
//! Procedure for Set Covering*, Operations Research 44(6):875-890, and
//! Berthold (2014), *Primal Heuristics in Mixed Integer Programming*, Springer.

use milp_core::{clock, problem, space};

use crate::heur::verify;
use crate::kernel::{model, structure, trail};
use crate::{heur, policy};

/// Tuning parameters for [`run_set_cover`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetCoverConfig {
    /// Maximum Lagrangian subgradient multiplier updates per invocation.
    pub max_subgradient_iters: usize,
    /// Minimum number of extracted covering/partition rows to activate search.
    pub min_cover_rows: usize,
}

impl Default for SetCoverConfig {
    fn default() -> Self {
        Self {
            max_subgradient_iters: 24,
            min_cover_rows: 1,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CoverTerm {
    col: usize,
    sense_one: bool,
    weight: i64,
}

#[derive(Clone, Debug)]
struct CoverRow {
    terms: Vec<CoverTerm>,
    rhs: i64,
    is_equality: bool,
}

#[derive(Clone, Copy, Debug)]
struct ColOcc {
    row: usize,
    sense_one: bool,
    weight: i64,
}

struct SurrogateCover {
    binary_cols: Vec<usize>,
    costs: Vec<f64>,
    rows: Vec<CoverRow>,
    col_occ: Vec<Vec<ColOcc>>,
}

impl SurrogateCover {
    fn extract(
        km: &model::Model,
        st: &structure::Structure,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let ncols = km.num_cols();
        let cols = km.columns();
        let raw_costs = verify::objective_coeffs_f64(km);
        let mut binary_cols = Vec::new();
        let mut is_bin = vec![false; ncols];

        for (c, spec) in cols.iter().enumerate() {
            if (c & 63) == 0 {
                if frame.is_expired() {
                    return None;
                }
                frame.record(clock::CounterFamily::Detection, 8);
            }
            if spec.binary {
                binary_cols.push(c);
                if let Some(b) = is_bin.get_mut(c) {
                    *b = true;
                }
            }
        }

        if binary_cols.is_empty() {
            return None;
        }

        let mut rows = Vec::new();
        let mut col_occ = vec![Vec::new(); ncols];

        // Extract binary linear covering / partitioning rows plus VUB-projected rows.
        for (r, spec) in km.linear_rows().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let raw_terms = km.linear_terms(r);
            if raw_terms.is_empty() {
                continue;
            }
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(raw_terms.len().div_ceil(8)).unwrap_or(1),
            );

            let (r_lo, r_hi) = spec.range.bounds();
            let mut terms = Vec::new();
            let mut neg_offset: i64 = 0;
            let mut usable = true;

            for t in raw_terms {
                let c = t.column.slot();
                if is_bin.get(c).copied().unwrap_or(false) {
                    if t.coeff > 0 {
                        terms.push(CoverTerm {
                            col: c,
                            sense_one: true,
                            weight: t.coeff,
                        });
                    } else if t.coeff < 0 {
                        let abs_w = t.coeff.saturating_abs();
                        terms.push(CoverTerm {
                            col: c,
                            sense_one: false,
                            weight: abs_w,
                        });
                        neg_offset = neg_offset.saturating_add(abs_w);
                    }
                } else if t.coeff > 0 {
                    // Attempt exact VUB projection x_c <= M * b_j + d.
                    if let Some(vub) = st.vubs.entries_of(t.column).first()
                        && vub.factor > 0
                        && is_bin.get(vub.binary.slot()).copied().unwrap_or(false)
                        && let Ok(projected_w) =
                            i64::try_from(i128::from(t.coeff).saturating_mul(vub.factor.max(1)))
                    {
                        terms.push(CoverTerm {
                            col: vub.binary.slot(),
                            sense_one: true,
                            weight: projected_w,
                        });
                        if let Ok(off) =
                            i64::try_from(i128::from(t.coeff).saturating_mul(vub.offset))
                        {
                            neg_offset = neg_offset.saturating_sub(off);
                        }
                    } else {
                        usable = false;
                        break;
                    }
                } else {
                    usable = false;
                    break;
                }
            }

            if !usable || terms.is_empty() {
                continue;
            }
            let Some(lo_req) = r_lo else {
                continue;
            };
            let shifted_rhs = lo_req.saturating_add(neg_offset);
            if shifted_rhs <= 0 {
                continue;
            }
            let is_equality = r_hi.is_some_and(|h| h == lo_req);
            let rid = rows.len();
            for &ct in &terms {
                if let Some(occ) = col_occ.get_mut(ct.col) {
                    occ.push(ColOcc {
                        row: rid,
                        sense_one: ct.sense_one,
                        weight: ct.weight,
                    });
                }
            }
            rows.push(CoverRow {
                terms,
                rhs: shifted_rhs,
                is_equality,
            });
        }

        // Also ingest native cardinality AtLeast / Equal rows.
        for (slot, card) in km.cardinalities().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            if card.rhs == 0 {
                continue;
            }
            let is_eq = match card.sense {
                problem::constraint::CardinalitySense::AtLeast => false,
                problem::constraint::CardinalitySense::Equal => true,
                problem::constraint::CardinalitySense::AtMost => continue,
            };
            let cols_slice = km.cardinality_columns(slot);
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(cols_slice.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let terms: Vec<CoverTerm> = cols_slice
                .iter()
                .filter(|c| c.slot() < ncols)
                .map(|c| CoverTerm {
                    col: c.slot(),
                    sense_one: true,
                    weight: 1,
                })
                .collect();
            if terms.is_empty() {
                continue;
            }
            let rid = rows.len();
            for &ct in &terms {
                if let Some(occ) = col_occ.get_mut(ct.col) {
                    occ.push(ColOcc {
                        row: rid,
                        sense_one: true,
                        weight: 1,
                    });
                }
            }
            rows.push(CoverRow {
                terms,
                rhs: i64::from(card.rhs),
                is_equality: is_eq,
            });
        }

        Some(Self {
            binary_cols,
            costs: raw_costs,
            rows,
            col_occ,
        })
    }
}

/// Runs the Balas-Carrera Lagrangian set-covering/partitioning heuristic
/// strictly inside `clock`'s active frame budget.
pub fn run_set_cover(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: SetCoverConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }

    let slot = heur::ledger::RuleFamily::SetCover.slot();
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(None);
    }

    let cover = {
        let mut setup_frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let extracted = SurrogateCover::extract(km, st, &mut setup_frame);
        let _ = setup_frame.finish();
        let Some(c) = extracted else {
            return Ok(None);
        };
        c
    };

    if cover.rows.len() < cfg.min_cover_rows.max(1) {
        return Ok(None);
    }

    let obj_coeffs = verify::objective_coeffs_i64(km);
    let relaxed = verify::relaxation_values(km, relaxation);

    let nrows = cover.rows.len();
    let mut multipliers = vec![1.0_f64; nrows];
    let mut best_ub = f64::INFINITY;
    let mut best: Option<heur::PrimalCandidate> = None;

    for iter in 0..cfg.max_subgradient_iters.max(1) {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));

        // 1. Reduced costs and dual binary iterate.
        let mut red_costs = vec![0.0_f64; ncols];
        let mut x_bin = vec![0_i64; ncols];
        let mut lag_dual = 0.0_f64;
        for (r, row) in cover.rows.iter().enumerate() {
            let lambda = multipliers.get(r).copied().unwrap_or(1.0);
            lag_dual += lambda * (row.rhs as f64);
        }

        for &c in &cover.binary_cols {
            if frame.is_expired() {
                break;
            }
            frame.record(clock::CounterFamily::Polish, 1);
            let mut rc = cover.costs.get(c).copied().unwrap_or(0.0);
            for occ in cover.col_occ.get(c).map_or(&[][..], Vec::as_slice) {
                let lam = multipliers.get(occ.row).copied().unwrap_or(1.0);
                if occ.sense_one {
                    rc -= lam * (occ.weight as f64);
                } else {
                    rc += lam * (occ.weight as f64);
                }
            }
            if let Some(rc_slot) = red_costs.get_mut(c) {
                *rc_slot = rc;
            }
            let rx_bias = relaxed.get(c).copied().unwrap_or(0.0);
            let pick = i64::from(rc < -1e-9 || (rc.abs() <= 1e-9 && rx_bias > 0.5));
            if pick == 1 {
                lag_dual += rc;
            }
            if let Some(xs) = x_bin.get_mut(c) {
                *xs = pick;
            }
        }

        // 2. Greedy primal cover repair + Chvatal redundancy removal.
        if !frame.is_expired() {
            greedy_repair_and_prune(&cover, &red_costs, &multipliers, &mut x_bin, &mut frame);
        }

        // 3. Subgradient update along violated rows.
        let mut grad_sq = 0.0_f64;
        let mut row_slacks = vec![0_i64; nrows];
        for (r, row) in cover.rows.iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            let mut cov: i64 = 0;
            for &t in &row.terms {
                let xv = x_bin.get(t.col).copied().unwrap_or(0);
                let active = if t.sense_one { xv == 1 } else { xv == 0 };
                if active {
                    cov = cov.saturating_add(t.weight);
                }
            }
            let subgrad = row.rhs.saturating_sub(cov);
            if let Some(rs) = row_slacks.get_mut(r) {
                *rs = subgrad;
            }
            if subgrad != 0 {
                let sg = subgrad as f64;
                grad_sq += sg * sg;
            }
        }

        if grad_sq > 0.0 && !frame.is_expired() {
            let ub_proxy = if best_ub.is_finite() {
                best_ub
            } else {
                lag_dual.abs() + 16.0
            };
            let gap = (ub_proxy - lag_dual).max(1.0);
            let step = (1.0 / ((iter + 2) as f64)) * (gap / grad_sq);
            for (r, row) in cover.rows.iter().enumerate() {
                let sg = row_slacks.get(r).copied().unwrap_or(0) as f64;
                if let Some(m) = multipliers.get_mut(r) {
                    let next = *m + step * sg;
                    *m = if row.is_equality {
                        next.clamp(-1e6, 1e6)
                    } else {
                        next.clamp(0.0, 1e6)
                    };
                }
            }
        }

        let expired = frame.is_expired();
        let _ = frame.finish();
        if expired {
            break;
        }

        // Complete non-binary columns and run exact model verification.
        let mut full_vals = vec![0_i64; ncols];
        for (c, spec) in km.columns().iter().enumerate() {
            if spec.binary {
                if let Some(t) = full_vals.get_mut(c) {
                    *t = x_bin.get(c).copied().unwrap_or(0);
                }
            } else {
                let cbox = trail::ColBox {
                    lower: spec.lower,
                    upper: spec.upper,
                    integrality: spec.integrality,
                };
                let seed = verify::initial_integer_seed_in_box(
                    &cbox,
                    obj_coeffs.get(c).copied().unwrap_or(0),
                    st.locks.get(spec.id),
                );
                if let Some(t) = full_vals.get_mut(c) {
                    *t = seed;
                }
            }
        }

        if let Some(cand) = verify::complete_and_verify_i64(
            km,
            &full_vals,
            lp_policy,
            heur::CandidateSource::Rounding,
            slot,
            cancel,
            clock,
        )? {
            if let Some(fval) = verify::rational_to_f64(&cand.objective)
                && fval < best_ub
            {
                best_ub = fval;
            }
            let better = best
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective);
            if better {
                best = Some(cand);
            }
        }
    }

    Ok(best)
}

fn greedy_repair_and_prune(
    cover: &SurrogateCover,
    red_costs: &[f64],
    multipliers: &[f64],
    x_bin: &mut [i64],
    frame: &mut clock::ClockFrame<'_>,
) {
    let mut row_cov = vec![0_i64; cover.rows.len()];
    for (r, row) in cover.rows.iter().enumerate() {
        let mut sum: i64 = 0;
        for &t in &row.terms {
            let xv = x_bin.get(t.col).copied().unwrap_or(0);
            if (t.sense_one && xv == 1) || (!t.sense_one && xv == 0) {
                sum = sum.saturating_add(t.weight);
            }
        }
        if let Some(rc) = row_cov.get_mut(r) {
            *rc = sum;
        }
    }

    // Greedily turn on best reduced-cost / uncovered-count column for uncovered rows.
    for (r, row) in cover.rows.iter().enumerate() {
        if frame.is_expired() {
            return;
        }
        let cur_cov = row_cov.get(r).copied().unwrap_or(0);
        if cur_cov >= row.rhs {
            continue;
        }
        let mut deficit = row.rhs - cur_cov;
        let mut cands: Vec<(f64, usize)> = row
            .terms
            .iter()
            .filter_map(|t| {
                let xv = x_bin.get(t.col).copied().unwrap_or(0);
                let flip_helps = (t.sense_one && xv == 0) || (!t.sense_one && xv == 1);
                if !flip_helps {
                    return None;
                }
                let mut gain = 0.0_f64;
                for occ in cover.col_occ.get(t.col).map_or(&[][..], Vec::as_slice) {
                    let cov = row_cov.get(occ.row).copied().unwrap_or(0);
                    let r_rhs = cover.rows.get(occ.row).map_or(0, |cr| cr.rhs);
                    if occ.sense_one && cov < r_rhs {
                        gain +=
                            multipliers.get(occ.row).copied().unwrap_or(1.0) * (occ.weight as f64);
                    }
                }
                let cost = cover.costs.get(t.col).copied().unwrap_or(0.0).max(0.01);
                let score = cost / gain.max(1e-3);
                Some((score, t.col))
            })
            .collect();

        cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, c) in cands {
            if deficit <= 0 || frame.is_expired() {
                break;
            }
            frame.record(clock::CounterFamily::Polish, 1);
            let old = x_bin.get(c).copied().unwrap_or(0);
            let new_v = if old == 0 { 1 } else { 0 };
            if let Some(xs) = x_bin.get_mut(c) {
                *xs = new_v;
            }
            for occ in cover.col_occ.get(c).map_or(&[][..], Vec::as_slice) {
                let delta = if (occ.sense_one && new_v == 1) || (!occ.sense_one && new_v == 0) {
                    occ.weight
                } else {
                    -occ.weight
                };
                if let Some(rc) = row_cov.get_mut(occ.row) {
                    *rc = rc.saturating_add(delta);
                }
                if occ.row == r && delta > 0 {
                    deficit = deficit.saturating_sub(delta);
                }
            }
        }
    }

    // Chvatal redundancy removal in descending cost order.
    let mut prune_order: Vec<(f64, usize)> = cover
        .binary_cols
        .iter()
        .filter(|&&c| x_bin.get(c).copied().unwrap_or(0) == 1)
        .map(|&c| {
            let prio = -cover.costs.get(c).copied().unwrap_or(0.0)
                - 0.01 * red_costs.get(c).copied().unwrap_or(0.0);
            (prio, c)
        })
        .collect();
    prune_order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    for (_, c) in prune_order {
        if frame.is_expired() {
            return;
        }
        frame.record(clock::CounterFamily::Polish, 1);
        let occs = cover.col_occ.get(c).map_or(&[][..], Vec::as_slice);
        let safe = occs.iter().all(|occ| {
            let cov = row_cov.get(occ.row).copied().unwrap_or(0);
            let rhs = cover.rows.get(occ.row).map_or(0, |r| r.rhs);
            if occ.sense_one {
                cov.saturating_sub(occ.weight) >= rhs
            } else {
                true
            }
        });
        if safe {
            if let Some(xs) = x_bin.get_mut(c) {
                *xs = 0;
            }
            for occ in occs {
                let delta = if occ.sense_one {
                    -occ.weight
                } else {
                    occ.weight
                };
                if let Some(rc) = row_cov.get_mut(occ.row) {
                    *rc = rc.saturating_add(delta);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::kernel::model;
    use crate::policy;

    #[test]
    fn set_cover_solves_weighted_set_covering_instance() {
        let mut b = problem::builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
        let sets: &[&[usize]] = &[&[0, 1, 2], &[1, 3, 4], &[2, 4, 5], &[0, 3, 5]];
        for (idx, members) in sets.iter().enumerate() {
            let terms: Vec<_> = members
                .iter()
                .filter_map(|&m| vars.get(m).map(|&col| (col, 1_i64)))
                .collect();
            b.add_linear(
                terms,
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(idx).unwrap_or(0),
                )),
            )
            .expect("cover row");
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &c)| (c, i64::try_from(i + 1).unwrap_or(1)))
            .collect();
        b.add_level(
            problem::objective::Sense::Minimize,
            obj,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let res = super::run_set_cover(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::SetCoverConfig::default(),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(res.is_some());
    }
}
