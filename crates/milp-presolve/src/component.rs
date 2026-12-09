//! Canonical incidence-graph connected-component decomposition and exact trivial solvers.
//!
//! Unfixed variables, non-redundant linear constraint rows, and indicator constraints induce a
//! canonical bipartite graph whose connected components decouple into independent
//! [`problem::MipProblem`] subproblems ordered by `(unfixed_cols, active_rows, min_col_id)`.
//! Exact `i128` box-redundancy detection allows unfixed components linked only by redundant
//! constraints (including pre-attached placeholder hold rows) to split cleanly, while tiny or
//! zero-row fragments solve exactly without LP overhead.
//!
//! # References
//!
//! - Robert E. Tarjan (1972). Depth-first search and linear graph algorithms. SIAM Journal on
//!   Computing 1(2):146-160.
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, Dieter Weninger (2020).
//!   Presolve reductions in mixed integer programming. INFORMS Journal on Computing 32(2):473-506.

use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};

use milp_core::model::{annotation, builder, column, key, level, problem, row, tie};
use milp_core::space::point;
use milp_core::{certificate, clock, domain};

/// Maximum unfixed integer variables admitted by the LP-free trivial component solver.
pub const TRIVIAL_VAR_LIMIT: usize = 12;

/// Maximum Cartesian box size admitted by the LP-free DFS solver when active rows exist.
const TRIVIAL_BOX_LIMIT: u64 = 4096;

/// Projected independent subproblem for one connected component of unfixed variables.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentSlice {
    /// Projected subproblem restricted to this component's columns and active rows.
    pub problem: problem::MipProblem,
    /// Original column identifiers mapped by `local_slot -> original_col`, sorted ascending.
    pub orig_cols: Vec<column::Id>,
    /// Original row identifiers retained in this component, sorted ascending.
    pub orig_rows: Vec<row::Id>,
    /// Count of active non-empty rows retained in this component.
    pub active_rows: usize,
    /// Minimum original column identifier owned by this component.
    pub min_col: column::Id,
}

/// Outcome of canonical connected-component decomposition on a [`problem::MipProblem`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decomposition {
    /// Fixed-column evaluation or box-activity check proved global infeasibility in exact `i128`.
    Infeasible,
    /// Every column is fixed and all constraints are satisfied by those fixed values.
    AllFixed {
        /// All original column identifiers paired with their fixed `i64` values.
        fixed_values: Vec<(column::Id, i64)>,
    },
    /// Problem decomposes into canonical unfixed components ordered ascending by
    /// `(orig_cols.len(), active_rows, min_col)`.
    Components {
        /// Fixed original columns eliminated prior to component partitioning.
        fixed_values: Vec<(column::Id, i64)>,
        /// Disjoint unfixed components in deterministic canonical order.
        components: Vec<ComponentSlice>,
    },
    /// Decomposition bypassed cleanly due to `i128` accumulation range limits; keep problem whole.
    Bypassed,
}

/// Result of attempting an exact LP-free `i128` solve on a trivial component.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrivialVerdict {
    /// Solved to exact optimality without constructing an LP relaxation.
    Optimal {
        /// Exact integral optimal assignment over `problem.columns()`.
        point: point::Point,
        /// Exact objective value `sum c_j x_j + offset` at `active_level`.
        objective: i128,
    },
    /// Proved infeasible in exact `i128` arithmetic.
    Infeasible,
    /// Proved unbounded along a verified exact integral recession ray.
    Unbounded {
        /// Exact integral improving direction over `problem.columns()`.
        ray: certificate::Ray,
    },
    /// Component requires the full MIP/LP solver (too many variables, active continuous rows, or
    /// arithmetic range outside `i128`).
    NotEligible,
}

/// Internal per-row analysis after substituting fixed columns.
enum RowDisposition {
    Elide,
    Active {
        orig_row: row::Id,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
    },
}

/// Kept active row descriptor during component assembly.
struct ActiveRow {
    orig_row: row::Id,
    terms: Vec<(column::Id, i64)>,
    range: domain::Range,
    origin: row::Origin,
}

/// Per-component intermediate accumulator during linear-time projection.
struct CompAccum {
    orig_cols: Vec<column::Id>,
    rows: Vec<ActiveRow>,
    obj_terms: Vec<Vec<(column::Id, i64)>>,
    indicators: Vec<(column::Id, column::Id, row::Id)>,
    ties: Vec<tie::Entry>,
}

/// Precomputed active row over local unfixed indices `0..u` for fast exact DFS.
struct CompactRow {
    terms: Vec<(usize, i128)>,
    rem_lo: Option<i128>,
    rem_hi: Option<i128>,
}

/// Variable descriptor inside [`solve_trivial`] DFS.
struct DfsVar {
    orig_col: column::Id,
    lo: i64,
    hi: i64,
    cost: i128,
}

/// Additional objective level projected onto DFS variables for canonical leaf tie-breaking.
struct AuxLevel {
    fixed_val: i128,
    coeffs: Vec<i128>,
}

/// Shared DFS context and incumbent state for LP-free tiny-component enumeration.
struct DfsSearch<'a> {
    vars: &'a [DfsVar],
    rows: &'a [CompactRow],
    suffix_min: &'a [Vec<i128>],
    suffix_max: &'a [Vec<i128>],
    obj_suffix_min: &'a [i128],
    tie_coeffs: &'a [Vec<i128>],
    tail_levels: &'a [AuxLevel],
    head_levels: &'a [AuxLevel],
    has_leaf_tiebreak: bool,
    respect_tie: bool,
    clock: &'a mut clock::WorkClock,
    current: Vec<i64>,
    best_obj: Option<i128>,
    best_tail: Vec<i128>,
    best_tie: Vec<i128>,
    best_head: Vec<i128>,
    best_assign: Vec<i64>,
}

/// Detects fixed columns, eliminates box-redundant rows, and decomposes remaining constraints and
/// unfixed variables into canonical BFS connected components in `O(N + M + nnz)` time.
pub fn decompose(problem: &problem::MipProblem, clock: &mut clock::WorkClock) -> Decomposition {
    let columns = problem.columns();
    let rows = problem.rows();
    let n_cols = columns.len();
    let n_rows = rows.len();

    clock.record(clock::CounterFamily::Detection, 1);

    let mut fixed_flags: Vec<Option<i64>> = Vec::with_capacity(n_cols);
    let mut fixed_values: Vec<(column::Id, i64)> = Vec::new();
    let mut unfixed_to_slot: Vec<Option<usize>> = vec![None; n_cols];
    let mut slot_to_orig: Vec<column::Id> = Vec::new();

    for (col_id, col) in columns.iter() {
        if let Some(b) = col.finite()
            && b.is_fixed()
        {
            let v = b.lower();
            fixed_flags.push(Some(v));
            fixed_values.push((col_id, v));
        } else {
            let unfixed_idx = slot_to_orig.len();
            fixed_flags.push(None);
            if let Some(slot) = unfixed_to_slot.get_mut(col_id.slot()) {
                *slot = Some(unfixed_idx);
            }
            slot_to_orig.push(col_id);
        }
    }

    let mut dispositions: Vec<Option<RowDisposition>> = Vec::with_capacity(n_rows);
    for (row_id, listed) in rows.iter() {
        match analyze_row(row_id, listed, columns, &fixed_flags) {
            RowAnalysis::Infeasible => return Decomposition::Infeasible,
            RowAnalysis::Bypass => return Decomposition::Bypassed,
            RowAnalysis::Disposed(disp) => dispositions.push(Some(disp)),
        }
    }

    let n_unfixed = slot_to_orig.len();
    if n_unfixed == 0 {
        return Decomposition::AllFixed { fixed_values };
    }

    let mut active_rows_terms: Vec<ActiveRow> = Vec::new();
    let mut orig_row_to_active: Vec<Option<usize>> = vec![None; n_rows];
    let mut col_adj: Vec<Vec<usize>> = vec![Vec::new(); n_unfixed];
    let mut row_adj: Vec<Vec<usize>> = Vec::new();

    for (orig_row_slot, disp_opt) in dispositions.into_iter().enumerate() {
        let Some(RowDisposition::Active {
            orig_row,
            terms,
            range,
        }) = disp_opt
        else {
            continue;
        };
        let Some(listed) = rows.get(orig_row) else {
            return Decomposition::Bypassed;
        };
        let ar_idx = active_rows_terms.len();
        if let Some(slot) = orig_row_to_active.get_mut(orig_row_slot) {
            *slot = Some(ar_idx);
        }
        let mut r_cols = Vec::with_capacity(terms.len());
        for &(c_id, _) in &terms {
            if let Some(u_idx) = unfixed_to_slot.get(c_id.slot()).copied().flatten() {
                if let Some(list) = col_adj.get_mut(u_idx) {
                    list.push(ar_idx);
                }
                r_cols.push(u_idx);
            }
        }
        row_adj.push(r_cols);
        active_rows_terms.push(ActiveRow {
            orig_row,
            terms,
            range,
            origin: listed.origin(),
        });
    }

    // Explicitly couple active indicator pairs into their backing row adjacency if needed.
    for ind in problem.indicators().records() {
        if let (Some(lit_u), Some(forced_u), Some(ar_idx)) = (
            unfixed_to_slot.get(ind.literal().slot()).copied().flatten(),
            unfixed_to_slot.get(ind.forced().slot()).copied().flatten(),
            orig_row_to_active.get(ind.row().slot()).copied().flatten(),
        ) && let (Some(lit_list), Some(forced_list), Some(r_cols)) = (
            col_adj.get(lit_u).cloned(),
            col_adj.get(forced_u).cloned(),
            row_adj.get_mut(ar_idx),
        ) {
            if !lit_list.contains(&ar_idx) {
                if let Some(l) = col_adj.get_mut(lit_u) {
                    l.push(ar_idx);
                }
                r_cols.push(lit_u);
            }
            if !forced_list.contains(&ar_idx) {
                if let Some(f) = col_adj.get_mut(forced_u) {
                    f.push(ar_idx);
                }
                r_cols.push(forced_u);
            }
        }
    }

    clock.record(clock::CounterFamily::Scan, (n_cols + n_rows) as u64);

    let mut visited_col = vec![false; n_unfixed];
    let mut visited_row = vec![false; active_rows_terms.len()];
    let mut queue_col: VecDeque<usize> = VecDeque::new();
    let mut raw_comps: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();

    for start_u in 0..n_unfixed {
        if visited_col.get(start_u).copied().unwrap_or(true) {
            continue;
        }
        if let Some(slot) = visited_col.get_mut(start_u) {
            *slot = true;
        }
        queue_col.push_back(start_u);

        let mut comp_cols: Vec<usize> = Vec::new();
        let mut comp_rows: Vec<usize> = Vec::new();

        while let Some(u_idx) = queue_col.pop_front() {
            comp_cols.push(u_idx);
            if let Some(adj_rows) = col_adj.get(u_idx) {
                for &ar_idx in adj_rows {
                    if visited_row.get(ar_idx).copied().unwrap_or(true) {
                        continue;
                    }
                    if let Some(slot) = visited_row.get_mut(ar_idx) {
                        *slot = true;
                    }
                    comp_rows.push(ar_idx);
                    if let Some(adj_cols) = row_adj.get(ar_idx) {
                        for &nbr_u in adj_cols {
                            if !visited_col.get(nbr_u).copied().unwrap_or(true) {
                                if let Some(slot) = visited_col.get_mut(nbr_u) {
                                    *slot = true;
                                }
                                queue_col.push_back(nbr_u);
                            }
                        }
                    }
                }
            }
        }

        comp_cols.sort_unstable();
        comp_rows.sort_unstable();
        raw_comps.push((comp_cols, comp_rows));
    }

    // Sort canonically ascending by (unfixed_cols, active_rows, min_col_id).
    raw_comps.sort_by(|a, b| {
        let a_min =
            a.0.first()
                .and_then(|&u| slot_to_orig.get(u).copied())
                .unwrap_or_else(|| column::Id::new(u32::MAX));
        let b_min =
            b.0.first()
                .and_then(|&u| slot_to_orig.get(u).copied())
                .unwrap_or_else(|| column::Id::new(u32::MAX));
        (a.0.len(), a.1.len(), a_min).cmp(&(b.0.len(), b.1.len(), b_min))
    });

    build_component_slices(
        problem,
        &fixed_flags,
        &fixed_values,
        &slot_to_orig,
        &active_rows_terms,
        raw_comps,
    )
}

/// Attempts to solve `problem` at `active_level` without calling an LP solver.
///
/// Exact on:
/// - `0` active rows (arbitrary integer or continuous columns with finite or free sides), checking
///   any empty rows and breaking ties along [`tie::Order`] when `respect_tie` is `true`, and
/// - up to [`TRIVIAL_VAR_LIMIT`] unfixed finite integer variables whose Cartesian product fits
///   within `4096` states via exact `i128` branch-and-bound with suffix activity bounds.
pub fn solve_trivial(
    problem: &problem::MipProblem,
    active_level: level::Id,
    respect_tie: bool,
    clock: &mut clock::WorkClock,
) -> TrivialVerdict {
    if !problem.indicators().records().is_empty() || !problem.families().is_empty() {
        return TrivialVerdict::NotEligible;
    }
    let columns = problem.columns();
    let rows = problem.rows();
    let Some(lvl_def) = problem.objectives().level(active_level) else {
        return TrivialVerdict::NotEligible;
    };
    let Some(active_obj) = problem.objectives().objective(lvl_def.objective()) else {
        return TrivialVerdict::NotEligible;
    };

    clock.record(clock::CounterFamily::Setup, 1);

    let n_cols = columns.len();
    let mut obj_coeffs = vec![0_i128; n_cols];
    for &(col_id, coeff) in active_obj.terms() {
        let Some(slot) = obj_coeffs.get_mut(col_id.slot()) else {
            return TrivialVerdict::NotEligible;
        };
        let Some(sum) = slot.checked_add(i128::from(coeff)) else {
            return TrivialVerdict::NotEligible;
        };
        *slot = sum;
    }

    let mut has_active_rows = false;
    for (_, listed) in rows.iter() {
        if listed.terms().is_empty() {
            if !listed.range().contains(0) {
                return TrivialVerdict::Infeasible;
            }
        } else {
            has_active_rows = true;
        }
    }

    if !has_active_rows {
        return solve_zero_row_component(
            problem,
            active_level,
            lvl_def.offset(),
            &obj_coeffs,
            respect_tie,
            clock,
        );
    }

    solve_tiny_dfs_component(
        problem,
        active_level,
        lvl_def.offset(),
        &obj_coeffs,
        respect_tie,
        clock,
    )
}

enum RowAnalysis {
    Infeasible,
    Bypass,
    Disposed(RowDisposition),
}

fn analyze_row(
    row_id: row::Id,
    listed: &row::Row,
    columns: &column::Columns,
    fixed_flags: &[Option<i64>],
) -> RowAnalysis {
    let mut fixed_sum: i128 = 0;
    let mut unfixed_terms: Vec<(column::Id, i64)> = Vec::new();
    let mut unfixed_min: Option<i128> = Some(0);
    let mut unfixed_max: Option<i128> = Some(0);

    for &(col_id, coeff) in listed.terms() {
        if coeff == 0 {
            continue;
        }
        let Some(col) = columns.get(col_id) else {
            return RowAnalysis::Bypass;
        };
        if let Some(v) = fixed_flags.get(col_id.slot()).copied().flatten() {
            let Some(term) = i128::from(coeff).checked_mul(i128::from(v)) else {
                return RowAnalysis::Bypass;
            };
            let Some(next) = fixed_sum.checked_add(term) else {
                return RowAnalysis::Bypass;
            };
            fixed_sum = next;
        } else {
            unfixed_terms.push((col_id, coeff));
            let c128 = i128::from(coeff);
            let (lo_end, hi_end) = if coeff > 0 {
                (col.lower().finite(), col.upper().finite())
            } else {
                (col.upper().finite(), col.lower().finite())
            };
            unfixed_min = match (unfixed_min, lo_end) {
                (Some(acc), Some(b)) => c128
                    .checked_mul(i128::from(b))
                    .and_then(|t| acc.checked_add(t)),
                _ => None,
            };
            unfixed_max = match (unfixed_max, hi_end) {
                (Some(acc), Some(b)) => c128
                    .checked_mul(i128::from(b))
                    .and_then(|t| acc.checked_add(t)),
                _ => None,
            };
        }
    }

    let (row_lo, row_hi) = listed.bounds();
    let rem_lo = match row_lo {
        Some(l) => {
            let Some(shifted) = i128::from(l).checked_sub(fixed_sum) else {
                return RowAnalysis::Bypass;
            };
            Some(shifted)
        }
        None => None,
    };
    let rem_hi = match row_hi {
        Some(u) => {
            let Some(shifted) = i128::from(u).checked_sub(fixed_sum) else {
                return RowAnalysis::Bypass;
            };
            Some(shifted)
        }
        None => None,
    };

    if let (Some(rl), Some(rh)) = (rem_lo, rem_hi)
        && rl > rh
    {
        return RowAnalysis::Infeasible;
    }
    if unfixed_terms.is_empty() {
        let lo_ok = rem_lo.is_none_or(|rl| 0 >= rl);
        let hi_ok = rem_hi.is_none_or(|rh| 0 <= rh);
        return if lo_ok && hi_ok {
            RowAnalysis::Disposed(RowDisposition::Elide)
        } else {
            RowAnalysis::Infeasible
        };
    }

    if let (Some(rl), Some(mx)) = (rem_lo, unfixed_max)
        && mx < rl
    {
        return RowAnalysis::Infeasible;
    }
    if let (Some(rh), Some(mn)) = (rem_hi, unfixed_min)
        && mn > rh
    {
        return RowAnalysis::Infeasible;
    }

    let lo_sat = rem_lo.is_none_or(|rl| unfixed_min.is_some_and(|mn| mn >= rl));
    let hi_sat = rem_hi.is_none_or(|rh| unfixed_max.is_some_and(|mx| mx <= rh));
    if lo_sat && hi_sat {
        return RowAnalysis::Disposed(RowDisposition::Elide);
    }

    let range = if fixed_sum == 0 {
        listed.range()
    } else if let Some(r) = to_domain_range(rem_lo, rem_hi) {
        r
    } else {
        return RowAnalysis::Bypass;
    };

    RowAnalysis::Disposed(RowDisposition::Active {
        orig_row: row_id,
        terms: unfixed_terms,
        range,
    })
}

fn build_component_slices(
    problem: &problem::MipProblem,
    fixed_flags: &[Option<i64>],
    fixed_values: &[(column::Id, i64)],
    slot_to_orig: &[column::Id],
    active_rows_terms: &[ActiveRow],
    raw_comps: Vec<(Vec<usize>, Vec<usize>)>,
) -> Decomposition {
    let n_cols = problem.columns().len();
    let n_rows = problem.rows().len();
    let num_comps = raw_comps.len();
    let num_objs = problem.objectives().objectives().len();
    let num_levels = problem.objectives().levels().count();

    let mut col_map: Vec<Option<(usize, column::Id)>> = vec![None; n_cols];
    let mut row_map: Vec<Option<(usize, row::Id)>> = vec![None; n_rows];

    let mut accums: Vec<CompAccum> = Vec::with_capacity(num_comps);
    for (c_idx, (u_cols, ar_rows)) in raw_comps.into_iter().enumerate() {
        let mut orig_cols = Vec::with_capacity(u_cols.len());
        for (local_slot, &u_idx) in u_cols.iter().enumerate() {
            let Some(&orig_col) = slot_to_orig.get(u_idx) else {
                return Decomposition::Bypassed;
            };
            let Ok(local_u32) = u32::try_from(local_slot) else {
                return Decomposition::Bypassed;
            };
            let local_col = column::Id::new(local_u32);
            if let Some(slot) = col_map.get_mut(orig_col.slot()) {
                *slot = Some((c_idx, local_col));
            }
            orig_cols.push(orig_col);
        }

        let mut rows_out = Vec::with_capacity(ar_rows.len());
        for (local_r_slot, &ar_idx) in ar_rows.iter().enumerate() {
            let Some(active) = active_rows_terms.get(ar_idx) else {
                return Decomposition::Bypassed;
            };
            let Ok(local_u32) = u32::try_from(local_r_slot) else {
                return Decomposition::Bypassed;
            };
            let local_row = row::Id::new(local_u32);
            if let Some(slot) = row_map.get_mut(active.orig_row.slot()) {
                *slot = Some((c_idx, local_row));
            }
            let mut mapped_terms = Vec::with_capacity(active.terms.len());
            for &(orig_c, coeff) in &active.terms {
                let Some((owner, local_c)) = col_map.get(orig_c.slot()).copied().flatten() else {
                    return Decomposition::Bypassed;
                };
                if owner != c_idx {
                    return Decomposition::Bypassed;
                }
                mapped_terms.push((local_c, coeff));
            }
            rows_out.push(ActiveRow {
                orig_row: active.orig_row,
                terms: mapped_terms,
                range: active.range,
                origin: active.origin,
            });
        }

        accums.push(CompAccum {
            orig_cols,
            rows: rows_out,
            obj_terms: vec![Vec::new(); num_objs],
            indicators: Vec::new(),
            ties: Vec::new(),
        });
    }

    let mut fixed_obj_offsets = vec![0_i128; num_objs];
    for (obj_idx, obj) in problem.objectives().objectives().iter().enumerate() {
        for &(orig_c, coeff) in obj.terms() {
            if let Some(v) = fixed_flags.get(orig_c.slot()).copied().flatten() {
                let Some(prod) = i128::from(coeff).checked_mul(i128::from(v)) else {
                    return Decomposition::Bypassed;
                };
                let Some(slot) = fixed_obj_offsets.get_mut(obj_idx) else {
                    return Decomposition::Bypassed;
                };
                let Some(sum) = slot.checked_add(prod) else {
                    return Decomposition::Bypassed;
                };
                *slot = sum;
            } else if let Some((c_idx, local_c)) = col_map.get(orig_c.slot()).copied().flatten()
                && let Some(comp) = accums.get_mut(c_idx)
                && let Some(terms) = comp.obj_terms.get_mut(obj_idx)
            {
                terms.push((local_c, coeff));
            } else {
                return Decomposition::Bypassed;
            }
        }
    }

    for ind in problem.indicators().records() {
        let (Some((c_lit, local_lit)), Some((c_for, local_for)), Some((c_row, local_row))) = (
            col_map.get(ind.literal().slot()).copied().flatten(),
            col_map.get(ind.forced().slot()).copied().flatten(),
            row_map.get(ind.row().slot()).copied().flatten(),
        ) else {
            continue;
        };
        if c_lit != c_for || c_lit != c_row {
            return Decomposition::Bypassed;
        }
        if let Some(comp) = accums.get_mut(c_lit) {
            comp.indicators.push((local_lit, local_for, local_row));
        }
    }

    for entry in problem.tie().entries() {
        if let Some((c_idx, local_c)) = col_map.get(entry.column().slot()).copied().flatten()
            && let Some(comp) = accums.get_mut(c_idx)
        {
            comp.ties
                .push(tie::Entry::new(entry.coordinate(), local_c, entry.scale()));
        }
    }

    let mut slices = Vec::with_capacity(num_comps);
    for (c_idx, accum) in accums.into_iter().enumerate() {
        let mut pb = builder::Builder::new();
        let mut local_columns = Vec::with_capacity(accum.orig_cols.len());
        for &orig_c in &accum.orig_cols {
            let Some(col) = problem.columns().get(orig_c) else {
                return Decomposition::Bypassed;
            };
            if pb.add_column(*col).is_err() {
                return Decomposition::Bypassed;
            }
            local_columns.push(*col);
        }

        let mut orig_rows = Vec::with_capacity(accum.rows.len());
        for active in accum.rows {
            if pb
                .row_domain(active.terms, active.range, active.origin)
                .is_err()
            {
                return Decomposition::Bypassed;
            }
            orig_rows.push(active.orig_row);
        }

        let active_rows = orig_rows.len();

        for terms in &accum.obj_terms {
            if pb.objective(terms.clone()).is_err() {
                return Decomposition::Bypassed;
            }
        }

        for lvl_slot in 0..num_levels {
            let Ok(lvl_u32) = u32::try_from(lvl_slot) else {
                return Decomposition::Bypassed;
            };
            let Some(orig_lvl) = problem.objectives().level(level::Id::new(lvl_u32)) else {
                return Decomposition::Bypassed;
            };
            let base_offset = if c_idx == 0 {
                let Some(fixed_off) = fixed_obj_offsets.get(orig_lvl.objective().slot()) else {
                    return Decomposition::Bypassed;
                };
                let Some(combined) = orig_lvl.offset().checked_add(*fixed_off) else {
                    return Decomposition::Bypassed;
                };
                combined
            } else {
                0
            };
            let grid = accum
                .obj_terms
                .get(orig_lvl.objective().slot())
                .and_then(|terms| derive_grid(&local_columns, terms, base_offset));
            let mapped_row = orig_lvl.row().and_then(|r| {
                row_map
                    .get(r.slot())
                    .copied()
                    .flatten()
                    .and_then(|(owner, local_r)| (owner == c_idx).then_some(local_r))
            });
            let next_lvl = level::Level::new(
                orig_lvl.objective(),
                base_offset,
                grid,
                orig_lvl.rule(),
                mapped_row,
                orig_lvl.position(),
            );
            if pb.level(next_lvl).is_err() {
                return Decomposition::Bypassed;
            }
        }

        for (lit, forced, r) in accum.indicators {
            let lit_binary = local_columns.get(lit.slot()).is_some_and(|col| {
                col.integrality() == column::Integrality::Integer
                    && col
                        .finite()
                        .is_some_and(|b| b.lower() == 0 && b.upper() == 1)
            });
            let forced_pos = local_columns
                .get(forced.slot())
                .and_then(column::Column::finite)
                .is_some_and(|b| b.upper() > 0);
            if lit_binary && forced_pos && pb.indicator(lit, forced, r).is_err() {
                return Decomposition::Bypassed;
            }
        }

        for t_entry in accum.ties {
            if pb.tie(t_entry).is_err() {
                return Decomposition::Bypassed;
            }
        }

        let prios: Vec<Option<_>> = accum
            .orig_cols
            .iter()
            .map(|orig_c| problem.priorities().class(*orig_c))
            .collect();
        if pb
            .priorities(prios, problem.priorities().indicators())
            .is_err()
        {
            return Decomposition::Bypassed;
        }

        for annot in problem.annotations().entries() {
            let vals = match annot.target() {
                annotation::Target::Columns => accum
                    .orig_cols
                    .iter()
                    .map(|orig_c| annot.values().get(orig_c.slot()).copied().flatten())
                    .collect(),
                annotation::Target::Rows => orig_rows
                    .iter()
                    .map(|orig_r| annot.values().get(orig_r.slot()).copied().flatten())
                    .collect(),
            };
            if pb.annotate(annot.key(), annot.target(), vals).is_err() {
                return Decomposition::Bypassed;
            }
        }

        let mut comp_problem = pb.build();
        if !problem.keys().is_empty() {
            let col_keys = accum
                .orig_cols
                .iter()
                .map(|orig_c| problem.keys().column(*orig_c))
                .collect();
            let row_keys = orig_rows
                .iter()
                .map(|orig_r| problem.keys().row(*orig_r))
                .collect();
            if let Ok(keyed) = comp_problem
                .clone()
                .keyed(key::Keys::new(col_keys, row_keys))
            {
                comp_problem = keyed;
            }
        }

        let min_col = accum
            .orig_cols
            .first()
            .copied()
            .unwrap_or_else(|| column::Id::new(0));
        slices.push(ComponentSlice {
            problem: comp_problem,
            orig_cols: accum.orig_cols,
            orig_rows,
            active_rows,
            min_col,
        });
    }

    Decomposition::Components {
        fixed_values: fixed_values.to_vec(),
        components: slices,
    }
}

fn to_domain_range(lower: Option<i128>, upper: Option<i128>) -> Option<domain::Range> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if lo > hi {
                return None;
            }
            let lo64 = i64::try_from(lo).ok()?;
            let hi64 = i64::try_from(hi).ok()?;
            if lo64 == hi64 {
                Some(domain::Range::Equal(lo64))
            } else {
                domain::Range::between(lo64, hi64).ok()
            }
        }
        (Some(lo), None) => Some(domain::Range::AtLeast(i64::try_from(lo).ok()?)),
        (None, Some(hi)) => Some(domain::Range::AtMost(i64::try_from(hi).ok()?)),
        (None, None) => None,
    }
}

fn derive_grid(
    columns: &[column::Column],
    terms: &[(column::Id, i64)],
    offset: i128,
) -> Option<i128> {
    let mut gcd = 0_u128;
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let info = columns.get(col.slot())?;
        if info.integrality() != column::Integrality::Integer {
            return None;
        }
        gcd = gcd_u128(gcd, i128::from(coeff).unsigned_abs());
    }
    gcd = gcd_u128(gcd, offset.unsigned_abs());
    let step = if gcd == 0 { 1 } else { gcd };

    i128::try_from(step).ok()
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

fn solve_zero_row_component(
    problem: &problem::MipProblem,
    active_level: level::Id,
    offset: i128,
    obj_coeffs: &[i128],
    respect_tie: bool,
    clock: &mut clock::WorkClock,
) -> TrivialVerdict {
    let columns = problem.columns();
    let n_cols = columns.len();
    clock.record(clock::CounterFamily::Scan, n_cols as u64);

    // Collect per-column tie weights by coordinate when `respect_tie` is active.
    let tie_per_col: Vec<BTreeMap<u32, i128>> =
        if respect_tie && !problem.tie().entries().is_empty() {
            let mut per_col = vec![BTreeMap::new(); n_cols];
            for entry in problem.tie().entries() {
                if entry.scale() == 0 {
                    continue;
                }
                if let Some(map) = per_col.get_mut(entry.column().slot()) {
                    let coord = entry.coordinate().get();
                    let next = map
                        .get(&coord)
                        .copied()
                        .unwrap_or(0_i128)
                        .checked_add(i128::from(entry.scale()));
                    let Some(val) = next else {
                        return TrivialVerdict::NotEligible;
                    };
                    if val == 0 {
                        map.remove(&coord);
                    } else {
                        map.insert(coord, val);
                    }
                }
            }
            per_col
        } else {
            Vec::new()
        };

    let mut fallback_dir = vec![0_i8; n_cols];
    let mut level_order: Vec<level::Id> = problem
        .objectives()
        .levels()
        .filter_map(|(id, _)| (id > active_level).then_some(id))
        .collect();
    for (id, _) in problem.objectives().levels() {
        if id < active_level {
            level_order.push(id);
        }
    }
    for lvl_id in level_order {
        let Some(lvl) = problem.objectives().level(lvl_id) else {
            continue;
        };
        let Some(obj) = problem.objectives().objective(lvl.objective()) else {
            continue;
        };
        let mut sums = vec![0_i128; n_cols];
        for &(col_id, coeff) in obj.terms() {
            if let Some(slot) = sums.get_mut(col_id.slot()) {
                let Some(next) = slot.checked_add(i128::from(coeff)) else {
                    return TrivialVerdict::NotEligible;
                };
                *slot = next;
            }
        }
        for (slot, dir) in fallback_dir.iter_mut().enumerate() {
            if *dir == 0
                && let Some(&w) = sums.get(slot)
                && w != 0
            {
                *dir = if w > 0 { 1 } else { -1 };
            }
        }
    }

    let mut values = Vec::with_capacity(n_cols);
    let mut obj = offset;

    for (col_id, col) in columns.iter() {
        let c = obj_coeffs.get(col_id.slot()).copied().unwrap_or(0);
        let picked = match c.cmp(&0) {
            Ordering::Greater => match col.lower() {
                column::Side::Finite(lo) => lo,
                column::Side::Free => {
                    return if earlier_levels_zero(problem, active_level, col_id) {
                        TrivialVerdict::Unbounded {
                            ray: certificate::Ray::new(vec![(col_id, -1)]),
                        }
                    } else {
                        TrivialVerdict::NotEligible
                    };
                }
            },
            Ordering::Less => match col.upper() {
                column::Side::Finite(hi) => hi,
                column::Side::Free => {
                    return if earlier_levels_zero(problem, active_level, col_id) {
                        TrivialVerdict::Unbounded {
                            ray: certificate::Ray::new(vec![(col_id, 1)]),
                        }
                    } else {
                        TrivialVerdict::NotEligible
                    };
                }
            },
            Ordering::Equal => {
                let tie_dir = tie_per_col
                    .get(col_id.slot())
                    .and_then(|map| map.values().next().copied());
                match tie_dir {
                    Some(w) if w > 0 => match col.upper() {
                        column::Side::Finite(hi) => hi,
                        column::Side::Free => col.lower().finite().unwrap_or(0),
                    },
                    Some(w) if w < 0 => match col.lower() {
                        column::Side::Finite(lo) => lo,
                        column::Side::Free => col.upper().finite().unwrap_or(0),
                    },
                    _ => match fallback_dir.get(col_id.slot()).copied().unwrap_or(0) {
                        d if d < 0 => col
                            .upper()
                            .finite()
                            .or_else(|| col.lower().finite())
                            .unwrap_or(0),
                        _ => col
                            .lower()
                            .finite()
                            .or_else(|| col.upper().finite())
                            .unwrap_or(0),
                    },
                }
            }
        };

        let Some(term) = c.checked_mul(i128::from(picked)) else {
            return TrivialVerdict::NotEligible;
        };
        let Some(next) = obj.checked_add(term) else {
            return TrivialVerdict::NotEligible;
        };
        obj = next;
        values.push(picked);
    }

    TrivialVerdict::Optimal {
        point: point::Point::new(values),
        objective: obj,
    }
}

fn earlier_levels_zero(
    problem: &problem::MipProblem,
    active_level: level::Id,
    col_id: column::Id,
) -> bool {
    for (id, lvl) in problem.objectives().levels() {
        if id >= active_level {
            break;
        }
        let Some(obj) = problem.objectives().objective(lvl.objective()) else {
            return false;
        };
        let sum: i128 = obj
            .terms()
            .iter()
            .filter(|&&(c, _)| c == col_id)
            .map(|&(_, coeff)| i128::from(coeff))
            .sum();
        if sum != 0 {
            return false;
        }
    }

    true
}

fn solve_tiny_dfs_component(
    problem: &problem::MipProblem,
    active_level: level::Id,
    offset: i128,
    obj_coeffs: &[i128],
    respect_tie: bool,
    clock: &mut clock::WorkClock,
) -> TrivialVerdict {
    let columns = problem.columns();
    let n_cols = columns.len();
    let mut fixed_values: Vec<Option<i64>> = Vec::with_capacity(n_cols);
    let mut orig_to_var: Vec<Option<usize>> = vec![None; n_cols];
    let mut vars: Vec<DfsVar> = Vec::new();
    let mut fixed_obj: i128 = offset;
    let mut box_prod: u64 = 1;

    for (col_id, col) in columns.iter() {
        let Some(b) = col.finite() else {
            return TrivialVerdict::NotEligible;
        };
        let c = obj_coeffs.get(col_id.slot()).copied().unwrap_or(0);
        if b.is_fixed() {
            let v = b.lower();
            fixed_values.push(Some(v));
            let Some(term) = c.checked_mul(i128::from(v)) else {
                return TrivialVerdict::NotEligible;
            };
            let Some(next) = fixed_obj.checked_add(term) else {
                return TrivialVerdict::NotEligible;
            };
            fixed_obj = next;
        } else {
            if col.integrality() != column::Integrality::Integer {
                return TrivialVerdict::NotEligible;
            }
            if vars.len() >= TRIVIAL_VAR_LIMIT {
                return TrivialVerdict::NotEligible;
            }
            let width = i128::from(b.upper())
                .saturating_sub(i128::from(b.lower()))
                .saturating_add(1);
            let Ok(width_u64) = u64::try_from(width) else {
                return TrivialVerdict::NotEligible;
            };
            box_prod = box_prod.saturating_mul(width_u64);
            if box_prod > TRIVIAL_BOX_LIMIT {
                return TrivialVerdict::NotEligible;
            }
            let var_idx = vars.len();
            if let Some(slot) = orig_to_var.get_mut(col_id.slot()) {
                *slot = Some(var_idx);
            }
            fixed_values.push(None);
            vars.push(DfsVar {
                orig_col: col_id,
                lo: b.lower(),
                hi: b.upper(),
                cost: c,
            });
        }
    }

    let mut compact_rows = Vec::new();
    for (_, listed) in problem.rows().iter() {
        let mut fixed_sum: i128 = 0;
        let mut dense = vec![0_i128; vars.len()];
        for &(col_id, coeff) in listed.terms() {
            if coeff == 0 {
                continue;
            }
            if let Some(v) = fixed_values.get(col_id.slot()).copied().flatten() {
                let Some(term) = i128::from(coeff).checked_mul(i128::from(v)) else {
                    return TrivialVerdict::NotEligible;
                };
                let Some(next) = fixed_sum.checked_add(term) else {
                    return TrivialVerdict::NotEligible;
                };
                fixed_sum = next;
            } else if let Some(var_idx) = orig_to_var.get(col_id.slot()).copied().flatten()
                && let Some(slot) = dense.get_mut(var_idx)
            {
                let Some(sum) = slot.checked_add(i128::from(coeff)) else {
                    return TrivialVerdict::NotEligible;
                };
                *slot = sum;
            } else {
                return TrivialVerdict::NotEligible;
            }
        }
        let (r_lo, r_hi) = listed.bounds();
        let rem_lo = match r_lo {
            Some(l) => match i128::from(l).checked_sub(fixed_sum) {
                Some(v) => Some(v),
                None => return TrivialVerdict::NotEligible,
            },
            None => None,
        };
        let rem_hi = match r_hi {
            Some(u) => match i128::from(u).checked_sub(fixed_sum) {
                Some(v) => Some(v),
                None => return TrivialVerdict::NotEligible,
            },
            None => None,
        };
        let terms: Vec<(usize, i128)> = dense
            .into_iter()
            .enumerate()
            .filter(|&(_, c)| c != 0)
            .collect();
        if terms.is_empty() {
            let ok_lo = rem_lo.is_none_or(|rl| 0 >= rl);
            let ok_hi = rem_hi.is_none_or(|rh| 0 <= rh);
            if !ok_lo || !ok_hi {
                return TrivialVerdict::Infeasible;
            }
            continue;
        }
        compact_rows.push(CompactRow {
            terms,
            rem_lo,
            rem_hi,
        });
    }

    let u = vars.len();
    let m = compact_rows.len();
    let mut suffix_min = vec![vec![0_i128; m]; u + 1];
    let mut suffix_max = vec![vec![0_i128; m]; u + 1];

    for (r_idx, r) in compact_rows.iter().enumerate() {
        let mut r_coeffs = vec![0_i128; u];
        for &(var_idx, c) in &r.terms {
            if let Some(slot) = r_coeffs.get_mut(var_idx) {
                *slot = c;
            }
        }
        let mut s_min = 0_i128;
        let mut s_max = 0_i128;
        for d in (0..u).rev() {
            if let (Some(var), Some(&c)) = (vars.get(d), r_coeffs.get(d))
                && c != 0
            {
                let (lo_t, hi_t) = match (
                    c.checked_mul(i128::from(var.lo)),
                    c.checked_mul(i128::from(var.hi)),
                ) {
                    (Some(a), Some(b)) => {
                        if a <= b {
                            (a, b)
                        } else {
                            (b, a)
                        }
                    }
                    _ => return TrivialVerdict::NotEligible,
                };
                let (Some(next_min), Some(next_max)) =
                    (s_min.checked_add(lo_t), s_max.checked_add(hi_t))
                else {
                    return TrivialVerdict::NotEligible;
                };
                s_min = next_min;
                s_max = next_max;
            }
            if let Some(slot) = suffix_min.get_mut(d).and_then(|v| v.get_mut(r_idx)) {
                *slot = s_min;
            }
            if let Some(slot) = suffix_max.get_mut(d).and_then(|v| v.get_mut(r_idx)) {
                *slot = s_max;
            }
        }
    }

    let mut obj_suffix_min = vec![0_i128; u + 1];
    let mut o_min = 0_i128;
    for d in (0..u).rev() {
        if let Some(var) = vars.get(d)
            && var.cost != 0
        {
            let (Some(a), Some(b)) = (
                var.cost.checked_mul(i128::from(var.lo)),
                var.cost.checked_mul(i128::from(var.hi)),
            ) else {
                return TrivialVerdict::NotEligible;
            };
            let lo_t = a.min(b);
            let Some(next) = o_min.checked_add(lo_t) else {
                return TrivialVerdict::NotEligible;
            };
            o_min = next;
        }
        if let Some(slot) = obj_suffix_min.get_mut(d) {
            *slot = o_min;
        }
    }

    let mut tie_coeffs: Vec<Vec<i128>> = Vec::new();
    let use_tie = respect_tie && !problem.tie().entries().is_empty();
    if use_tie {
        let mut coord_map: BTreeMap<u32, Vec<i128>> = BTreeMap::new();
        for entry in problem.tie().entries() {
            if let Some(var_idx) = orig_to_var.get(entry.column().slot()).copied().flatten() {
                let row_vec = coord_map
                    .entry(entry.coordinate().get())
                    .or_insert_with(|| vec![0_i128; u]);
                if let Some(slot) = row_vec.get_mut(var_idx) {
                    let Some(sum) = slot.checked_add(i128::from(entry.scale())) else {
                        return TrivialVerdict::NotEligible;
                    };
                    *slot = sum;
                }
            }
        }
        tie_coeffs = coord_map.into_values().collect();
    }

    let mut row_acts = vec![0_i128; m];
    let mut row_coeffs_by_var: Vec<Vec<(usize, i128)>> = vec![Vec::new(); u];
    for (r_idx, r) in compact_rows.iter().enumerate() {
        for &(var_idx, c) in &r.terms {
            if let Some(list) = row_coeffs_by_var.get_mut(var_idx) {
                list.push((r_idx, c));
            }
        }
    }

    let Some((tail_levels, head_levels)) =
        build_aux_levels(problem, active_level, u, &fixed_values, &orig_to_var)
    else {
        return TrivialVerdict::NotEligible;
    };

    let num_tie = tie_coeffs.len();
    let has_leaf_tiebreak =
        (use_tie && num_tie > 0) || !tail_levels.is_empty() || !head_levels.is_empty();
    let mut search = DfsSearch {
        vars: &vars,
        rows: &compact_rows,
        suffix_min: &suffix_min,
        suffix_max: &suffix_max,
        obj_suffix_min: &obj_suffix_min,
        tie_coeffs: &tie_coeffs,
        tail_levels: &tail_levels,
        head_levels: &head_levels,
        has_leaf_tiebreak,
        respect_tie: use_tie,
        clock,
        current: vec![0; u],
        best_obj: None,
        best_tail: vec![0_i128; tail_levels.len()],
        best_tie: vec![0_i128; num_tie],
        best_head: vec![0_i128; head_levels.len()],
        best_assign: vec![0; u],
    };

    if !dfs_recurse(&mut search, &row_coeffs_by_var, &mut row_acts, 0, fixed_obj) {
        return TrivialVerdict::NotEligible;
    }

    let Some(best_obj) = search.best_obj else {
        return TrivialVerdict::Infeasible;
    };

    let mut full_values = Vec::with_capacity(n_cols);
    for (col_slot, f_val) in fixed_values.into_iter().enumerate() {
        if let Some(v) = f_val {
            full_values.push(v);
        } else if let Some(var_idx) = orig_to_var.get(col_slot).copied().flatten()
            && let Some(&assigned) = search.best_assign.get(var_idx)
        {
            full_values.push(assigned);
        } else {
            return TrivialVerdict::NotEligible;
        }
    }

    let _ = search.vars;

    TrivialVerdict::Optimal {
        point: point::Point::new(full_values),
        objective: best_obj,
    }
}

fn dfs_recurse(
    search: &mut DfsSearch<'_>,
    row_coeffs_by_var: &[Vec<(usize, i128)>],
    row_acts: &mut [i128],
    depth: usize,
    cur_obj: i128,
) -> bool {
    search.clock.record(clock::CounterFamily::Node, 1);

    let Some(&o_rem) = search.obj_suffix_min.get(depth) else {
        return false;
    };
    let Some(min_possible_obj) = cur_obj.checked_add(o_rem) else {
        return false;
    };
    if let Some(best) = search.best_obj {
        let prune = if search.has_leaf_tiebreak {
            min_possible_obj > best
        } else {
            min_possible_obj >= best
        };
        if prune {
            return true;
        }
    }

    if let (Some(s_min), Some(s_max)) = (search.suffix_min.get(depth), search.suffix_max.get(depth))
    {
        for (r_idx, r) in search.rows.iter().enumerate() {
            let (Some(&act), Some(&mn_rem), Some(&mx_rem)) =
                (row_acts.get(r_idx), s_min.get(r_idx), s_max.get(r_idx))
            else {
                return false;
            };
            let Some(min_act) = act.checked_add(mn_rem) else {
                return false;
            };
            let Some(max_act) = act.checked_add(mx_rem) else {
                return false;
            };
            if r.rem_lo.is_some_and(|rl| max_act < rl) || r.rem_hi.is_some_and(|rh| min_act > rh) {
                return true;
            }
        }
    } else {
        return false;
    }

    if depth == search.vars.len() {
        let is_strictly_better_obj = search.best_obj.is_none_or(|best| cur_obj < best);
        if is_strictly_better_obj {
            search.best_obj = Some(cur_obj);
            search.best_assign.copy_from_slice(&search.current);
            if !update_leaf_tiebreak(search, &search.current.clone()) {
                return false;
            }
        } else if search.has_leaf_tiebreak && search.best_obj == Some(cur_obj) {
            let Some(cand) = eval_leaf_tiebreak(search) else {
                return false;
            };
            let ord = cand
                .0
                .cmp(&search.best_tail)
                .then_with(|| search.best_tie.cmp(&cand.1))
                .then_with(|| cand.2.cmp(&search.best_head));
            if ord == Ordering::Less {
                search.best_tail = cand.0;
                search.best_tie = cand.1;
                search.best_head = cand.2;
                search.best_assign.copy_from_slice(&search.current);
            }
        }
        return true;
    }

    let Some(var) = search.vars.get(depth) else {
        return false;
    };
    let Some(r_terms) = row_coeffs_by_var.get(depth) else {
        return false;
    };

    let prefer_lo_first = var.cost >= 0;
    let total_vals = i128::from(var.hi) - i128::from(var.lo) + 1;
    for step in 0..total_vals {
        let val_i128 = if prefer_lo_first {
            i128::from(var.lo) + step
        } else {
            i128::from(var.hi) - step
        };
        let Ok(val) = i64::try_from(val_i128) else {
            return false;
        };
        let Some(delta_obj) = var.cost.checked_mul(val_i128) else {
            return false;
        };
        let Some(next_obj) = cur_obj.checked_add(delta_obj) else {
            return false;
        };
        if let Some(slot) = search.current.get_mut(depth) {
            *slot = val;
        }
        for &(r_idx, c) in r_terms {
            let Some(delta) = c.checked_mul(val_i128) else {
                return false;
            };
            if let Some(slot) = row_acts.get_mut(r_idx) {
                let Some(updated) = slot.checked_add(delta) else {
                    return false;
                };
                *slot = updated;
            }
        }

        let ok = dfs_recurse(search, row_coeffs_by_var, row_acts, depth + 1, next_obj);

        for &(r_idx, c) in r_terms {
            if let Some(delta) = c.checked_mul(val_i128)
                && let Some(slot) = row_acts.get_mut(r_idx)
            {
                *slot -= delta;
            }
        }

        if !ok {
            return false;
        }
    }

    let _ = var.orig_col;
    true
}

fn build_aux_levels(
    problem: &problem::MipProblem,
    active_level: level::Id,
    num_unfixed: usize,
    fixed_values: &[Option<i64>],
    orig_to_var: &[Option<usize>],
) -> Option<(Vec<AuxLevel>, Vec<AuxLevel>)> {
    let mut tail = Vec::new();
    let mut head = Vec::new();

    for (lvl_id, lvl_def) in problem.objectives().levels() {
        if lvl_id == active_level {
            continue;
        }
        let obj = problem.objectives().objective(lvl_def.objective())?;
        let mut fixed_val = lvl_def.offset();
        let mut coeffs = vec![0_i128; num_unfixed];
        for &(col_id, coeff) in obj.terms() {
            if coeff == 0 {
                continue;
            }
            if let Some(v) = fixed_values.get(col_id.slot()).copied().flatten() {
                let term = i128::from(coeff).checked_mul(i128::from(v))?;
                fixed_val = fixed_val.checked_add(term)?;
            } else if let Some(var_idx) = orig_to_var.get(col_id.slot()).copied().flatten()
                && let Some(slot) = coeffs.get_mut(var_idx)
            {
                *slot = slot.checked_add(i128::from(coeff))?;
            } else {
                return None;
            }
        }
        let aux = AuxLevel { fixed_val, coeffs };
        if lvl_id > active_level {
            tail.push(aux);
        } else {
            head.push(aux);
        }
    }

    Some((tail, head))
}

fn eval_aux_levels(levels: &[AuxLevel], assign: &[i64], out: &mut [i128]) -> bool {
    for (idx, aux) in levels.iter().enumerate() {
        let mut sum = aux.fixed_val;
        for (&c, &v) in aux.coeffs.iter().zip(assign.iter()) {
            if c == 0 {
                continue;
            }
            let Some(prod) = c.checked_mul(i128::from(v)) else {
                return false;
            };
            let Some(next) = sum.checked_add(prod) else {
                return false;
            };
            sum = next;
        }
        if let Some(slot) = out.get_mut(idx) {
            *slot = sum;
        }
    }

    true
}

fn eval_leaf_tiebreak(search: &DfsSearch<'_>) -> Option<(Vec<i128>, Vec<i128>, Vec<i128>)> {
    let mut cand_tail = vec![0_i128; search.tail_levels.len()];
    let mut cand_tie = vec![0_i128; search.tie_coeffs.len()];
    let mut cand_head = vec![0_i128; search.head_levels.len()];
    if !eval_aux_levels(search.tail_levels, &search.current, &mut cand_tail) {
        return None;
    }
    if search.respect_tie
        && !search.tie_coeffs.is_empty()
        && !eval_tie_vector(search.tie_coeffs, &search.current, &mut cand_tie)
    {
        return None;
    }
    if !eval_aux_levels(search.head_levels, &search.current, &mut cand_head) {
        return None;
    }

    Some((cand_tail, cand_tie, cand_head))
}

fn update_leaf_tiebreak(search: &mut DfsSearch<'_>, current: &[i64]) -> bool {
    if !eval_aux_levels(search.tail_levels, current, &mut search.best_tail) {
        return false;
    }
    if search.respect_tie
        && !search.tie_coeffs.is_empty()
        && !eval_tie_vector(search.tie_coeffs, current, &mut search.best_tie)
    {
        return false;
    }
    if !eval_aux_levels(search.head_levels, current, &mut search.best_head) {
        return false;
    }

    true
}

fn eval_tie_vector(tie_coeffs: &[Vec<i128>], assign: &[i64], out: &mut [i128]) -> bool {
    for (coord_idx, coeffs) in tie_coeffs.iter().enumerate() {
        let mut sum = 0_i128;
        for (&c, &v) in coeffs.iter().zip(assign.iter()) {
            if c == 0 {
                continue;
            }
            let Some(prod) = c.checked_mul(i128::from(v)) else {
                return false;
            };
            let Some(next) = sum.checked_add(prod) else {
                return false;
            };
            sum = next;
        }
        if let Some(slot) = out.get_mut(coord_idx) {
            *slot = sum;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use milp_core::model::{builder, column, level, row, tie};
    use milp_core::{clock, domain};

    use crate::component;

    fn main_clock() -> clock::WorkClock {
        clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    #[test]
    fn decompose_sorts_canonically_and_elides_box_redundant_rows() {
        let mut pb = builder::Builder::new();
        let bin = domain::Bounds::new(0, 1).unwrap();
        let x0 = pb.column(bin, column::Integrality::Integer).unwrap();
        let x1 = pb.column(bin, column::Integrality::Integer).unwrap();
        let x2 = pb.column(bin, column::Integrality::Integer).unwrap();
        let x3 = pb
            .column(
                domain::Bounds::new(1, 1).unwrap(),
                column::Integrality::Integer,
            )
            .unwrap();
        let x4 = pb.column(bin, column::Integrality::Integer).unwrap();

        // Component B: {x0, x1} with 2 active rows; Component A: {x2, x4} with 1 active row.
        pb.row(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        pb.row(
            vec![(x0, 2), (x1, 1)],
            domain::Range::AtMost(2),
            row::Origin::Model(row::Tag::new(1)),
        )
        .unwrap();
        pb.row(
            vec![(x2, 1), (x4, 1)],
            domain::Range::Equal(1),
            row::Origin::Model(row::Tag::new(2)),
        )
        .unwrap();
        // Box-redundant placeholder Level 0 row touching all variables (should NOT couple).
        let placeholder = pb
            .row(
                vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1), (x4, 1)],
                domain::Range::AtMost(5),
                row::Origin::Level(level::Id::new(0)),
            )
            .unwrap();

        let obj = pb
            .objective(vec![(x0, 3), (x1, 2), (x2, 1), (x3, 7), (x4, 4)])
            .unwrap();
        pb.level(level::Level::new(
            obj,
            5,
            Some(1),
            level::Rule::Exact,
            Some(placeholder),
            level::Position::Last,
        ))
        .unwrap();
        let mip = pb.build();

        let mut clk = main_clock();
        let decomp = component::decompose(&mip, &mut clk);
        let component::Decomposition::Components {
            fixed_values,
            components,
        } = decomp
        else {
            panic!("expected 2 components, got {decomp:?}");
        };
        assert_eq!(fixed_values, vec![(x3, 1)]);
        assert_eq!(components.len(), 2);
        let first = components.first().unwrap();
        let second = components.get(1).unwrap();
        // Sorted ascending by (unfixed_cols, active_rows, min_col): {x2, x4} (2, 1, x2) before {x0, x1} (2, 2, x0).
        assert_eq!(first.orig_cols, vec![x2, x4]);
        assert_eq!(first.active_rows, 1);
        assert_eq!(second.orig_cols, vec![x0, x1]);
        assert_eq!(second.active_rows, 2);

        // Fixed offset `5 + 7*1 = 12` goes onto component 0; component 1 gets 0.
        let lvl0 = first.problem.objectives().level(level::Id::new(0)).unwrap();
        assert_eq!(lvl0.offset(), 12);
        assert_eq!(lvl0.row(), None);
        let lvl1 = second
            .problem
            .objectives()
            .level(level::Id::new(0))
            .unwrap();
        assert_eq!(lvl1.offset(), 0);
        assert_eq!(lvl1.row(), None);
    }

    #[test]
    fn trivial_solver_breaks_ties_exact_on_zero_rows_and_tiny_binary_fragments() {
        let mut pb = builder::Builder::new();
        let bin = domain::Bounds::new(0, 1).unwrap();
        let x0 = pb.column(bin, column::Integrality::Integer).unwrap();
        let x1 = pb.column(bin, column::Integrality::Integer).unwrap();
        let x2 = pb.column(bin, column::Integrality::Integer).unwrap();

        pb.row(
            vec![(x0, 1), (x1, 1), (x2, 1)],
            domain::Range::Equal(2),
            row::Origin::Model(row::Tag::new(0)),
        )
        .unwrap();
        let obj = pb.objective(vec![(x0, 5), (x1, 5), (x2, 5)]).unwrap();
        pb.level(level::Level::new(
            obj,
            0,
            Some(5),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        pb.tie(tie::Entry::new(tie::Coordinate::new(0), x2, 10))
            .unwrap();
        pb.tie(tie::Entry::new(tie::Coordinate::new(1), x1, 5))
            .unwrap();
        let mip = pb.build();

        let mut clk = main_clock();
        let verdict = component::solve_trivial(&mip, level::Id::new(0), true, &mut clk);
        assert_eq!(
            verdict,
            component::TrivialVerdict::Optimal {
                point: milp_core::space::point::Point::new(vec![0, 1, 1]),
                objective: 10,
            }
        );

        // Zero-row problem with negative cost, free upper side -> Unbounded ray.
        let mut unb = builder::Builder::new();
        let free_up = unb
            .sided(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let obj_u = unb.objective(vec![(free_up, -3)]).unwrap();
        unb.level(level::Level::new(
            obj_u,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let unb_mip = unb.build();
        let mut clk2 = main_clock();
        let unb_v = component::solve_trivial(&unb_mip, level::Id::new(0), false, &mut clk2);
        assert!(matches!(unb_v, component::TrivialVerdict::Unbounded { .. }));
    }
}
