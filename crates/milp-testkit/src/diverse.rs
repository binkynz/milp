//! Shared diverse randomized MILP fixture builders and exact mixed-witness verification.
//!
//! Generates feasible small MILP specifications across six structural archetypes for separator
//! contract testing and proof certification suites, together with exact `i128` feasibility
//! witnesses and fractional relaxation points.

use milp_core::domain;
use milp_core::problem::{column, constraint, objective};

use crate::{oracle, prng};

/// Structural archetype for generated diverse MILP test fixtures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiverseArchetype {
    /// Pure integer and binary instances with occasional equal-coefficient scaled rows.
    PureInteger,
    /// Mixed binary/flow models with variable upper/lower bounds and optional complementation.
    MixedVubFlow,
    /// Mixed or integer models with negative bounds, negative coefficients, and ranged rows.
    RangedNegative,
    /// Models featuring large scaled coefficients, odd slack, and high row dynamism.
    ExtremeRhs,
    /// Binary triangle and odd-cycle packing instances with mixed literal polarities.
    CliqueParity,
    /// Generalized upper bound (GUB) binary choices linked to an integer or continuous variable.
    GubImplied,
}

impl DiverseArchetype {
    /// Canonical ordered list of all six fixture archetypes.
    pub const ALL: [Self; 6] = [
        Self::PureInteger,
        Self::MixedVubFlow,
        Self::RangedNegative,
        Self::ExtremeRhs,
        Self::CliqueParity,
        Self::GubImplied,
    ];

    /// Maps an arbitrary index modulo `ALL.len()` to a [`DiverseArchetype`].
    #[must_use]
    pub const fn from_index(index: usize) -> Self {
        match index % Self::ALL.len() {
            0 => Self::PureInteger,
            1 => Self::MixedVubFlow,
            2 => Self::RangedNegative,
            3 => Self::ExtremeRhs,
            4 => Self::CliqueParity,
            _ => Self::GubImplied,
        }
    }
}

/// Checks whether an integer assignment `point` satisfies all column bounds, linear rows,
/// indicator constraints, and cardinality constraints of `spec` using exact `i128` arithmetic.
#[must_use]
pub fn check_mixed_witness_feasible(spec: &oracle::SmallMilp, point: &[i64]) -> bool {
    if point.len() != spec.columns.len() {
        return false;
    }
    for (col, &val) in spec.columns.iter().zip(point.iter()) {
        if val < col.lower || val > col.upper {
            return false;
        }
    }
    for row in &spec.rows {
        let act = oracle::eval_terms_i128(&row.terms, point);
        if !oracle::range_holds_i128(row.range, act) {
            return false;
        }
    }
    for ind in &spec.indicators {
        let Some(&lit) = point.get(ind.literal) else {
            return false;
        };
        let active = match ind.active_on {
            constraint::ActiveOn::One => lit == 1,
            constraint::ActiveOn::Zero => lit == 0,
        };
        let act = oracle::eval_terms_i128(&ind.terms, point);
        let payload_ok = oracle::range_holds_i128(ind.range, act);
        let ok = match ind.mode {
            constraint::IndicatorMode::If => !active || payload_ok,
            constraint::IndicatorMode::OnlyIf => !payload_ok || active,
            constraint::IndicatorMode::Iff => active == payload_ok,
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    for card in &spec.cardinalities {
        let mut count = 0_u32;
        for &idx in &card.vars {
            let Some(&val) = point.get(idx) else {
                return false;
            };
            if val != 0 {
                count = count.saturating_add(1);
            }
        }
        let ok = match card.sense {
            constraint::CardinalitySense::AtMost => count <= card.rhs,
            constraint::CardinalitySense::AtLeast => count >= card.rhs,
            constraint::CardinalitySense::Equal => count == card.rhs,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Collects exact `i128` feasible witness vectors for `spec`.
///
/// For pure-integer models within the enumeration budget (512 points), enumerates every feasible
/// integer assignment. Otherwise falls back to `anchor` plus the all-zero vector when feasible.
#[must_use]
pub fn collect_witnesses(spec: &oracle::SmallMilp, anchor: &[i64]) -> Vec<Vec<i128>> {
    let has_cont = spec
        .columns
        .iter()
        .any(|c| c.kind == column::Integrality::Continuous);
    let mut witnesses: Vec<Vec<i128>> = Vec::new();
    if !has_cont && let Some(all_feas) = spec.enumerate_feasible_integer_points(512) {
        for pt in all_feas {
            assert!(oracle::check_integer_assignment(spec, &pt));
            witnesses.push(pt.into_iter().map(i128::from).collect());
        }
    }
    if witnesses.is_empty() {
        witnesses.push(anchor.iter().copied().map(i128::from).collect());
        let zeros = vec![0_i64; spec.columns.len()];
        if check_mixed_witness_feasible(spec, &zeros) {
            witnesses.push(zeros.into_iter().map(i128::from).collect());
        }
    }
    witnesses
}

fn push_range_row_from_anchor(
    rows: &mut Vec<oracle::RowSpec>,
    terms: Vec<(usize, i64)>,
    anchor: &[i64],
    kind: u64,
    slack_lo: i64,
    slack_hi: i64,
) {
    let terms: Vec<(usize, i64)> = terms.into_iter().filter(|&(_, c)| c != 0).collect();
    if terms.is_empty() {
        return;
    }
    let Some(act) = i64::try_from(oracle::eval_terms_i128(&terms, anchor)).ok() else {
        return;
    };
    let s_lo = slack_lo.max(0);
    let s_hi = slack_hi.max(0);
    let range = match kind % 4 {
        0 => {
            let Some(hi) = act.checked_add(s_hi) else {
                return;
            };
            domain::Range::AtMost(hi)
        }
        1 => {
            let Some(lo) = act.checked_sub(s_lo) else {
                return;
            };
            domain::Range::AtLeast(lo)
        }
        2 => {
            let Some(lo) = act.checked_sub(s_lo) else {
                return;
            };
            let Some(hi) = act.checked_add(s_hi) else {
                return;
            };
            match domain::Between::new(lo, hi) {
                Ok(b) => domain::Range::Between(b),
                Err(_) => return,
            }
        }
        _ => domain::Range::Equal(act),
    };
    rows.push(oracle::RowSpec { terms, range });
}

fn build_pure_integer(
    rng: &mut prng::SplitMix64,
    columns: &mut Vec<oracle::ColumnSpec>,
    rows: &mut Vec<oracle::RowSpec>,
    anchor: &mut Vec<i64>,
    point: &mut Vec<f64>,
) {
    let n_vars = rng.range_usize(3, 5);
    for idx in 0..n_vars {
        let (lo, hi) = if idx < 2 || rng.range_usize(0, 1) == 0 {
            (0_i64, 1_i64)
        } else {
            (rng.range_i64(-2, 0), rng.range_i64(1, 3))
        };
        columns.push(oracle::ColumnSpec {
            lower: lo,
            upper: hi,
            kind: column::Integrality::Integer,
        });
        anchor.push(rng.range_i64(lo, hi));
        let frac = (rng.range_i64(15, 85) as f64) / 100.0;
        point.push((lo as f64) + ((hi - lo) as f64) * frac);
    }
    let n_rows = rng.range_usize(2, 5);
    let scale_first = rng.range_i64(2, 5);
    for r in 0..n_rows {
        let terms: Vec<(usize, i64)> = if r == 0 && rng.range_usize(0, 1) == 0 {
            // Equal-coefficient scaled row to trigger rounding cuts.
            (0..n_vars)
                .filter_map(|i| {
                    if i < 3 || rng.range_usize(0, 1) == 0 {
                        let sgn = if rng.range_usize(0, 3) == 0 { -1 } else { 1 };
                        Some((i, sgn * scale_first))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            (0..n_vars)
                .filter_map(|i| {
                    let c = rng.range_i64(-5, 5);
                    (c != 0).then_some((i, c))
                })
                .collect()
        };
        let s_lo = rng.range_i64(0, 3);
        let s_hi = rng.range_i64(0, 3);
        push_range_row_from_anchor(rows, terms, anchor, rng.next_u64(), s_lo, s_hi);
    }
}

fn build_mixed_vub_flow(
    rng: &mut prng::SplitMix64,
    columns: &mut Vec<oracle::ColumnSpec>,
    rows: &mut Vec<oracle::RowSpec>,
    anchor: &mut Vec<i64>,
    point: &mut Vec<f64>,
) {
    let n_bin = rng.range_usize(2, 3);
    let n_flow = rng.range_usize(1, 2);
    let cont_mode = rng.range_usize(0, 2);
    for _ in 0..n_bin {
        columns.push(oracle::ColumnSpec {
            lower: 0,
            upper: 1,
            kind: column::Integrality::Integer,
        });
        anchor.push(rng.range_i64(0, 1));
        point.push((rng.range_i64(20, 80) as f64) / 100.0);
    }
    for j in 0..n_flow {
        let cap = rng.range_i64(3, 8);
        let kind = if cont_mode == 0 || (cont_mode == 1 && j == 0) {
            column::Integrality::Continuous
        } else {
            column::Integrality::Integer
        };
        let b_val = anchor.get(j).copied().unwrap_or(0);
        let lo = if rng.range_usize(0, 3) == 0 { -2 } else { 0 };
        let y_lo = if b_val == 0 { lo.max(0) } else { 0 };
        let y_hi = if b_val == 0 { 0 } else { cap };
        columns.push(oracle::ColumnSpec {
            lower: lo,
            upper: cap,
            kind,
        });
        let y_a = rng.range_i64(y_lo, y_hi.max(y_lo));
        anchor.push(y_a);
        point.push((rng.range_i64(1, cap - 1) as f64) + 0.3);
        // VUB: y_j - cap * b_j <= 0 (or complemented).
        let comp = rng.range_usize(0, 3) == 0;
        if !comp {
            rows.push(oracle::RowSpec {
                terms: vec![(n_bin + j, 1), (j, -cap)],
                range: domain::Range::AtMost(0),
            });
        } else {
            let off = (y_a - cap * (1 - b_val)).max(0);
            rows.push(oracle::RowSpec {
                terms: vec![(n_bin + j, 1), (j, cap)],
                range: domain::Range::AtMost(cap + off),
            });
        }
        if rng.range_usize(0, 1) == 0 {
            let vlb_f = rng.range_i64(1, 2);
            if y_a >= vlb_f * b_val {
                rows.push(oracle::RowSpec {
                    terms: vec![(n_bin + j, 1), (j, -vlb_f)],
                    range: domain::Range::AtLeast(0),
                });
            }
        }
    }
    let mut flow_terms = Vec::new();
    for j in 0..n_flow {
        let sgn = if j > 0 && rng.range_usize(0, 2) == 0 {
            -1
        } else {
            1
        };
        flow_terms.push((n_bin + j, sgn * rng.range_i64(1, 3)));
    }
    if rng.range_usize(0, 1) == 0 && n_bin > n_flow {
        flow_terms.push((n_bin - 1, rng.range_i64(-3, 3)));
    }
    let slack = rng.range_i64(0, 3);
    push_range_row_from_anchor(rows, flow_terms, anchor, rng.next_u64(), slack, slack + 1);
}

fn build_ranged_negative(
    rng: &mut prng::SplitMix64,
    columns: &mut Vec<oracle::ColumnSpec>,
    rows: &mut Vec<oracle::RowSpec>,
    anchor: &mut Vec<i64>,
    point: &mut Vec<f64>,
) {
    let n_int = rng.range_usize(2, 4);
    let has_cont = rng.range_usize(0, 1) == 0;
    for idx in 0..n_int {
        let lo = rng.range_i64(-3, 0);
        let hi = if idx == 0 { 1 } else { rng.range_i64(1, 3) };
        columns.push(oracle::ColumnSpec {
            lower: lo,
            upper: hi,
            kind: column::Integrality::Integer,
        });
        anchor.push(rng.range_i64(lo, hi));
        let frac = (rng.range_i64(15, 85) as f64) / 100.0;
        point.push((lo as f64) + ((hi - lo) as f64) * frac);
    }
    if has_cont {
        let lo = rng.range_i64(-2, 0);
        let hi = rng.range_i64(2, 5);
        columns.push(oracle::ColumnSpec {
            lower: lo,
            upper: hi,
            kind: column::Integrality::Continuous,
        });
        anchor.push(rng.range_i64(lo, hi));
        point.push((lo as f64) + ((hi - lo) as f64) * 0.43);
    }
    let total = columns.len();
    let n_rows = rng.range_usize(2, 4);
    for r in 0..n_rows {
        let terms: Vec<(usize, i64)> = (0..total)
            .filter_map(|i| {
                let mag = rng.range_i64(1, 6);
                let sgn = if rng.range_usize(0, 1) == 0 { -1 } else { 1 };
                let keep = i < 2 || rng.range_usize(0, 2) > 0;
                keep.then_some((i, sgn * mag))
            })
            .collect();
        let kind = if r == 0 { 2 } else { rng.next_u64() };
        let s_lo = rng.range_i64(0, 4);
        let s_hi = rng.range_i64(0, 4);
        push_range_row_from_anchor(rows, terms, anchor, kind, s_lo, s_hi);
    }
}

fn build_extreme_rhs(
    rng: &mut prng::SplitMix64,
    columns: &mut Vec<oracle::ColumnSpec>,
    rows: &mut Vec<oracle::RowSpec>,
    anchor: &mut Vec<i64>,
    point: &mut Vec<f64>,
) {
    let n_int = rng.range_usize(2, 3);
    let has_cont = rng.range_usize(0, 1) == 0;
    let scales = [100_i64, 1_000, 10_000, 100_000, 1_000_000, 10_000_000];
    let scale = scales
        .get(rng.range_usize(0, scales.len() - 1))
        .copied()
        .unwrap_or(10_000);
    for idx in 0..n_int {
        let (lo, hi) = if idx == 0 {
            (0_i64, 1_i64)
        } else {
            (rng.range_i64(-1, 0), rng.range_i64(1, 3))
        };
        columns.push(oracle::ColumnSpec {
            lower: lo,
            upper: hi,
            kind: column::Integrality::Integer,
        });
        anchor.push(rng.range_i64(lo, hi));
        let frac = (rng.range_i64(20, 80) as f64) / 100.0;
        point.push((lo as f64) + ((hi - lo) as f64) * frac);
    }
    if has_cont {
        columns.push(oracle::ColumnSpec {
            lower: 0,
            upper: 5,
            kind: column::Integrality::Continuous,
        });
        anchor.push(rng.range_i64(0, 2));
        point.push(0.75);
    }
    let total = columns.len();
    // Scaled odd-slack row producing extreme RHS.
    let terms0: Vec<(usize, i64)> = (0..total)
        .map(|i| {
            let sgn = if rng.range_usize(0, 2) == 0 { -1 } else { 1 };
            let mag = rng.range_i64(1, 4) * scale;
            (i, sgn * mag)
        })
        .collect();
    let odd_hi = (scale / 2).max(1);
    let odd_lo = (scale / 3).max(1);
    push_range_row_from_anchor(rows, terms0, anchor, rng.next_u64(), odd_lo, odd_hi);
    // High-dynamism secondary row mixing small and scaled coefficients.
    let terms1: Vec<(usize, i64)> = (0..total)
        .map(|i| {
            let sgn = if rng.range_usize(0, 2) == 0 { -1 } else { 1 };
            let mag = if i == 0 {
                rng.range_i64(1, 3) * scale
            } else {
                rng.range_i64(1, 5)
            };
            (i, sgn * mag)
        })
        .collect();
    push_range_row_from_anchor(
        rows,
        terms1,
        anchor,
        rng.next_u64(),
        rng.range_i64(0, 3),
        rng.range_i64(0, 3),
    );
}

fn build_clique_parity(
    rng: &mut prng::SplitMix64,
    columns: &mut Vec<oracle::ColumnSpec>,
    rows: &mut Vec<oracle::RowSpec>,
    anchor: &mut Vec<i64>,
    point: &mut Vec<f64>,
) {
    let n_bin = rng.range_usize(3, 5);
    for _ in 0..n_bin {
        columns.push(oracle::ColumnSpec {
            lower: 0,
            upper: 1,
            kind: column::Integrality::Integer,
        });
        anchor.push(0);
        point.push(0.5);
    }
    // Pick at most one variable active in anchor for packing rows.
    let active_idx = rng.range_usize(0, n_bin - 1);
    if let Some(slot) = anchor.get_mut(active_idx) {
        *slot = 1;
    }
    let polarity: Vec<i64> = (0..n_bin)
        .map(|_| if rng.range_usize(0, 2) == 0 { -1 } else { 1 })
        .collect();
    // Triangle / odd-cycle edges with random literal polarities.
    for (i, j) in [(0, 1), (1, 2), (0, 2)] {
        let pi = polarity.get(i).copied().unwrap_or(1);
        let pj = polarity.get(j).copied().unwrap_or(1);
        let li = if pi > 0 {
            anchor.get(i).copied().unwrap_or(0)
        } else {
            1 - anchor.get(i).copied().unwrap_or(0)
        };
        let lj = if pj > 0 {
            anchor.get(j).copied().unwrap_or(0)
        } else {
            1 - anchor.get(j).copied().unwrap_or(0)
        };
        let offset = i64::from(pi < 0) + i64::from(pj < 0);
        let rhs = (1_i64).max(li + lj) - offset;
        if rng.range_usize(0, 2) == 0 {
            let act =
                pi * anchor.get(i).copied().unwrap_or(0) + pj * anchor.get(j).copied().unwrap_or(0);
            rows.push(oracle::RowSpec {
                terms: vec![(i, 2 * pi), (j, 2 * pj)],
                range: domain::Range::AtMost((2 * rhs).max(2 * act + 1)),
            });
        } else {
            rows.push(oracle::RowSpec {
                terms: vec![(i, pi), (j, pj)],
                range: domain::Range::AtMost(rhs),
            });
        }
    }
    if n_bin >= 4 {
        let terms: Vec<(usize, i64)> = (0..n_bin)
            .map(|i| {
                (
                    i,
                    polarity.get(i).copied().unwrap_or(1) * rng.range_i64(1, 3),
                )
            })
            .collect();
        push_range_row_from_anchor(rows, terms, anchor, rng.next_u64(), 1, 2);
    }
}

fn build_gub_implied(
    rng: &mut prng::SplitMix64,
    columns: &mut Vec<oracle::ColumnSpec>,
    rows: &mut Vec<oracle::RowSpec>,
    anchor: &mut Vec<i64>,
    point: &mut Vec<f64>,
) {
    let n_bin = rng.range_usize(2, 3);
    let active = rng.range_usize(0, n_bin - 1);
    for i in 0..n_bin {
        columns.push(oracle::ColumnSpec {
            lower: 0,
            upper: 1,
            kind: column::Integrality::Integer,
        });
        anchor.push(i64::from(i == active));
        point.push(1.0 / (n_bin as f64));
    }
    let z_lo = rng.range_i64(-2, 0);
    let z_hi = rng.range_i64(6, 12);
    let z_cont = rng.range_usize(0, 1) == 0;
    columns.push(oracle::ColumnSpec {
        lower: z_lo,
        upper: z_hi,
        kind: if z_cont {
            column::Integrality::Continuous
        } else {
            column::Integrality::Integer
        },
    });
    let z_idx = n_bin;
    let z_anchor = rng.range_i64(z_lo, (z_lo + 3).min(z_hi));
    anchor.push(z_anchor);
    point.push((z_hi as f64) * 0.65);

    let gub_terms: Vec<(usize, i64)> = (0..n_bin).map(|i| (i, 1)).collect();
    let gub_range = if rng.range_usize(0, 2) == 0 {
        domain::Range::Equal(1)
    } else {
        domain::Range::AtMost(1)
    };
    rows.push(oracle::RowSpec {
        terms: gub_terms,
        range: gub_range,
    });
    for i in 0..n_bin {
        let coeff = rng.range_i64(2, 7);
        let sign = if rng.range_usize(0, 3) == 0 { -1 } else { 1 };
        let terms = vec![(z_idx, 1), (i, sign * coeff)];
        let act = i64::try_from(oracle::eval_terms_i128(&terms, anchor)).unwrap_or(0);
        let rhs = if sign > 0 {
            act.max(z_hi - rng.range_i64(0, 2))
        } else {
            act
        };
        let range = if sign > 0 {
            domain::Range::AtMost(rhs)
        } else {
            domain::Range::AtLeast(rhs)
        };
        rows.push(oracle::RowSpec { terms, range });
    }
}

/// Deterministically builds a feasible [`oracle::SmallMilp`], exact `i128` feasibility witnesses, and a
/// fractional relaxation fallback point for `archetype` and `seed`.
#[must_use]
pub fn build_diverse_spec(
    archetype: DiverseArchetype,
    seed: u64,
) -> (oracle::SmallMilp, Vec<Vec<i128>>, Vec<f64>) {
    let mut rng = prng::SplitMix64::new(seed);
    let mut columns = Vec::new();
    let mut rows = Vec::new();
    let mut anchor = Vec::new();
    let mut point = Vec::new();

    match archetype {
        DiverseArchetype::PureInteger => {
            build_pure_integer(&mut rng, &mut columns, &mut rows, &mut anchor, &mut point);
        }
        DiverseArchetype::MixedVubFlow => {
            build_mixed_vub_flow(&mut rng, &mut columns, &mut rows, &mut anchor, &mut point);
        }
        DiverseArchetype::RangedNegative => {
            build_ranged_negative(&mut rng, &mut columns, &mut rows, &mut anchor, &mut point);
        }
        DiverseArchetype::ExtremeRhs => {
            build_extreme_rhs(&mut rng, &mut columns, &mut rows, &mut anchor, &mut point);
        }
        DiverseArchetype::CliqueParity => {
            build_clique_parity(&mut rng, &mut columns, &mut rows, &mut anchor, &mut point);
        }
        DiverseArchetype::GubImplied => {
            build_gub_implied(&mut rng, &mut columns, &mut rows, &mut anchor, &mut point);
        }
    }

    if rows.is_empty() {
        let terms: Vec<(usize, i64)> = (0..columns.len()).map(|i| (i, 1)).collect();
        let act = i64::try_from(oracle::eval_terms_i128(&terms, &anchor)).unwrap_or(0);
        rows.push(oracle::RowSpec {
            terms,
            range: domain::Range::AtMost(act.saturating_add(1)),
        });
    }

    let obj_terms: Vec<(usize, i64)> = (0..columns.len())
        .map(|i| (i, rng.range_i64(-2, 2)))
        .collect();
    let spec = oracle::SmallMilp {
        name: format!("diverse_{archetype:?}"),
        columns,
        rows,
        indicators: Vec::new(),
        cardinalities: Vec::new(),
        objectives: vec![oracle::ObjectiveSpec {
            sense: if rng.range_usize(0, 1) == 0 {
                objective::Sense::Minimize
            } else {
                objective::Sense::Maximize
            },
            terms: obj_terms,
            offset: 0,
            hold: oracle::HoldSpec::Exact,
        }],
        ties: Vec::new(),
    };

    assert!(
        check_mixed_witness_feasible(&spec, &anchor),
        "anchor must be feasible for {archetype:?} seed={seed}: spec={spec:?}, anchor={anchor:?}"
    );

    let witnesses = collect_witnesses(&spec, &anchor);
    (spec, witnesses, point)
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_archetypes_produce_feasible_witnesses_and_valid_problems() {
        for (idx, archetype) in super::DiverseArchetype::ALL.into_iter().enumerate() {
            assert_eq!(super::DiverseArchetype::from_index(idx), archetype);
            for seed in 0_u64..16 {
                let (spec, witnesses, point) = super::build_diverse_spec(archetype, seed);
                assert!(!witnesses.is_empty());
                assert_eq!(point.len(), spec.columns.len());
                assert!(spec.to_problem().is_some());
                for w in &witnesses {
                    let as_i64: Vec<i64> =
                        w.iter().filter_map(|&v| i64::try_from(v).ok()).collect();
                    assert_eq!(as_i64.len(), w.len());
                    assert!(super::check_mixed_witness_feasible(&spec, &as_i64));
                }
            }
        }
    }
}
