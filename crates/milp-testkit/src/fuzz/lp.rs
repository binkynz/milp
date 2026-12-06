//! Exact LP and MPS parse verification harnesses for [`super`].
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, and Daniel G. Espinoza (2007), "Exact
//!   solutions to linear programming problems", Operations Research Letters 35(6):693-699.

use arbitrary::{Arbitrary as _, Unstructured};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, Zero as _};

use milp::{lp as facade_lp, model as facade_model, mps as facade_mps};
use milp_core::{domain, raw};
use milp_exact::decimal;
use milp_format::mps;
use milp_lp::solver as lp_solver;

use crate::{checker, fuzz};

/// Fuzz target 1 (`mps_parse`): feeds arbitrary bytes into `milp_format::mps::Mps::parse`,
/// canonical round-trip formatting, and bounded `milp::mps::load_str` lowering.
///
/// Always returns `Ok(())`; any panic inside parsing, formatting, or scaling aborts the fuzzer.
pub(super) fn check_mps_parse(data: &[u8]) -> Result<(), fuzz::FuzzFailure> {
    let text_owned;
    let text = match std::str::from_utf8(data) {
        Ok(valid) => valid,
        Err(_) => {
            text_owned = String::from_utf8_lossy(data).into_owned();
            text_owned.as_str()
        }
    };

    if let Ok(parsed) = mps::Mps::parse(text) {
        if let Ok(formatted) = parsed.text() {
            let _ = mps::Mps::parse(&formatted);
        }
        if parsed.columns().len() <= 32 && parsed.rows().len() <= 32 {
            let _ = facade_mps::load_str(text);
        }
    }

    Ok(())
}

/// Fuzz target 2 (`lp_exact`): solves arbitrary small bounded/unbounded LPs through
/// [`milp::lp::Solver`] (and [`milp_lp::solver::LpSolver`] for boxed models) and checks every
/// optimality, Farkas infeasibility, and recession ray claim in exact rational arithmetic.
pub(super) fn check_lp_exact(data: &[u8]) -> Result<(), fuzz::FuzzFailure> {
    let mut u = Unstructured::new(data);
    let Ok(spec) = fuzz::FuzzLp::arbitrary(&mut u) else {
        return Ok(());
    };
    verify_lp_spec(&spec)
}

/// Runs the exact LP verification harness directly on a structured [`fuzz::FuzzLp`].
pub(super) fn verify_lp_spec(spec: &fuzz::FuzzLp) -> Result<(), fuzz::FuzzFailure> {
    let mut b = facade_lp::Builder::new();
    let mut vars = Vec::with_capacity(spec.bounds.len());
    for &bound in &spec.bounds {
        let mb = match bound {
            fuzz::FuzzLpBound::Bounded { lower, upper } => {
                facade_model::Bounds::between(lower, upper)
            }
            fuzz::FuzzLpBound::AtLeast(lo) => facade_model::Bounds::at_least(lo),
            fuzz::FuzzLpBound::AtMost(hi) => facade_model::Bounds::at_most(hi),
            fuzz::FuzzLpBound::Free => Ok(facade_model::Bounds::free()),
        }
        .map_err(|e| fuzz::FuzzFailure::Lp(format!("invalid column bounds: {e}")))?;
        let v = b
            .add_var(mb)
            .map_err(|e| fuzz::FuzzFailure::Lp(format!("add_var failed: {e}")))?;
        vars.push(v);
    }

    let mut row_handles = Vec::with_capacity(spec.rows.len());
    for row in &spec.rows {
        let terms: Vec<(facade_lp::Var, i64)> = row
            .terms
            .iter()
            .filter_map(|&(col, coeff)| vars.get(col).map(|&v| (v, coeff)))
            .collect();
        if terms.is_empty() {
            continue;
        }
        let range = super::to_facade_range(row.range)
            .map_err(|e| fuzz::FuzzFailure::Lp(format!("invalid row range: {e}")))?;
        let handle = b
            .add_row(terms, range)
            .map_err(|e| fuzz::FuzzFailure::Lp(format!("add_row failed: {e}")))?;
        row_handles.push(handle);
    }

    let sense = if spec.sense == fuzz::FuzzSense::Maximize {
        facade_model::Sense::Maximize
    } else {
        facade_model::Sense::Minimize
    };
    let obj_terms: Vec<(facade_lp::Var, i64)> = vars
        .iter()
        .copied()
        .zip(spec.costs.iter().copied())
        .filter(|&(_, c)| c != 0)
        .collect();
    b.set_objective(sense, obj_terms)
        .map_err(|e| fuzz::FuzzFailure::Lp(format!("set_objective failed: {e}")))?;

    let mut solver = match b.build() {
        Ok(s) => s,
        Err(facade_lp::Error::UnreachableRow | facade_lp::Error::Overflow) => return Ok(()),
        Err(e) => return Err(fuzz::FuzzFailure::Lp(format!("lp build error: {e}"))),
    };

    let outcome = solver
        .solve_with_pivots(10_000)
        .map_err(|e| fuzz::FuzzFailure::Lp(format!("lp solve error: {e}")))?;

    let (raw_model, free) = lp_to_raw(spec)?;
    let chk = checker::lp::LpChecker::steered(&raw_model, 0, &free)
        .map_err(|e| fuzz::FuzzFailure::Lp(format!("steered checker build failed: {e}")))?;

    match outcome.status() {
        facade_lp::Status::Optimal => {
            verify_lp_optimal(spec, &vars, &row_handles, &outcome)?;
        }
        facade_lp::Status::Infeasible => {
            verify_lp_infeasible(spec, &row_handles, &outcome)?;
        }
        facade_lp::Status::Unbounded | facade_lp::Status::InfeasibleOrUnbounded => {
            let ray = outcome.ray().ok_or_else(|| {
                fuzz::FuzzFailure::Lp("unbounded status without recession ray".into())
            })?;
            let entries: Vec<(usize, BigRational)> = ray
                .exact_entries()
                .iter()
                .map(|(v, delta)| (v.index(), BigRational::from(delta.clone())))
                .collect();
            chk.ray(&entries)
                .map_err(|e| fuzz::FuzzFailure::Lp(format!("invalid recession ray: {e}")))?;
        }
        facade_lp::Status::PivotLimit | facade_lp::Status::Unsolved => {}
        _ => {}
    }

    // When every column has finite bounds, also verify directly through `milp_lp::solver::LpSolver`.
    if free.iter().all(|&(lo, hi)| !lo && !hi) {
        verify_boxed_lp_solver(spec)?;
    }

    Ok(())
}

fn verify_lp_optimal(
    spec: &fuzz::FuzzLp,
    vars: &[facade_lp::Var],
    row_handles: &[facade_lp::Row],
    outcome: &facade_lp::Outcome,
) -> Result<(), fuzz::FuzzFailure> {
    let obj = outcome
        .objective()
        .ok_or_else(|| fuzz::FuzzFailure::Lp("optimal LP missing objective".into()))?;
    let bound = outcome
        .bound()
        .ok_or_else(|| fuzz::FuzzFailure::Lp("optimal LP missing bound".into()))?;
    if obj != bound {
        return Err(fuzz::FuzzFailure::Lp(format!(
            "optimal LP objective {obj} != bound {bound}"
        )));
    }

    let mut x = Vec::with_capacity(vars.len());
    for (&v, &b) in vars.iter().zip(&spec.bounds) {
        let val = outcome.primal(v).ok_or_else(|| {
            fuzz::FuzzFailure::Lp(format!("missing primal for var {}", v.index()))
        })?;
        let r = BigRational::from(val.clone());
        match b {
            fuzz::FuzzLpBound::Bounded { lower, upper } => {
                if r < BigRational::from_integer(BigInt::from(lower))
                    || r > BigRational::from_integer(BigInt::from(upper))
                {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "primal x[{}] = {r} outside [{lower}, {upper}]",
                        v.index()
                    )));
                }
            }
            fuzz::FuzzLpBound::AtLeast(lo) => {
                if r < BigRational::from_integer(BigInt::from(lo)) {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "primal x[{}] = {r} < {lo}",
                        v.index()
                    )));
                }
            }
            fuzz::FuzzLpBound::AtMost(hi) => {
                if r > BigRational::from_integer(BigInt::from(hi)) {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "primal x[{}] = {r} > {hi}",
                        v.index()
                    )));
                }
            }
            fuzz::FuzzLpBound::Free => {}
        }
        x.push(r);
    }

    for (idx, row) in spec.rows.iter().enumerate() {
        let mut act = BigRational::zero();
        for &(col, coeff) in &row.terms {
            if let Some(xv) = x.get(col) {
                act += xv * BigRational::from_integer(BigInt::from(coeff));
            }
        }
        let ok = match row.range {
            domain::Range::Equal(v) => act == BigRational::from_integer(BigInt::from(v)),
            domain::Range::AtLeast(v) => act >= BigRational::from_integer(BigInt::from(v)),
            domain::Range::AtMost(v) => act <= BigRational::from_integer(BigInt::from(v)),
            domain::Range::Between(b) => {
                act >= BigRational::from_integer(BigInt::from(b.lower()))
                    && act <= BigRational::from_integer(BigInt::from(b.upper()))
            }
        };
        if !ok {
            return Err(fuzz::FuzzFailure::Lp(format!(
                "row {idx} activity {act} violates {:?}",
                row.range
            )));
        }
    }

    let mut exact_obj = BigRational::zero();
    for (xv, &cost) in x.iter().zip(&spec.costs) {
        exact_obj += xv * BigRational::from_integer(BigInt::from(cost));
    }
    let claimed_obj = BigRational::from(obj.clone());
    if exact_obj != claimed_obj {
        return Err(fuzz::FuzzFailure::Lp(format!(
            "exact c^T x = {exact_obj} != claimed objective {claimed_obj}"
        )));
    }

    // Verify duals and reduced costs if provided (converting to minimization coordinates).
    let sign = if spec.sense == fuzz::FuzzSense::Maximize {
        BigInt::from(-1)
    } else {
        BigInt::from(1)
    };
    let mut y_min = Vec::with_capacity(row_handles.len());
    for (&rh, row) in row_handles.iter().zip(&spec.rows) {
        let Some(dv) = outcome.dual(rh) else {
            return Ok(());
        };
        let y_i = BigRational::from(dv.clone()) * BigRational::from_integer(sign.clone());
        let sign_ok = match row.range {
            domain::Range::AtLeast(_) => !y_i.is_negative(),
            domain::Range::AtMost(_) => !y_i.is_positive(),
            domain::Range::Equal(_) | domain::Range::Between(_) => true,
        };
        if !sign_ok {
            return Err(fuzz::FuzzFailure::Lp(format!(
                "dual y[{}] = {y_i} has wrong sign for {:?}",
                rh.index(),
                row.range
            )));
        }
        y_min.push(y_i);
    }

    let mut d_exact: Vec<BigRational> = spec
        .costs
        .iter()
        .map(|&c| BigRational::from_integer(BigInt::from(c) * &sign))
        .collect();
    for (row, y_i) in spec.rows.iter().zip(&y_min) {
        if y_i.is_zero() {
            continue;
        }
        for &(col, coeff) in &row.terms {
            if let Some(slot) = d_exact.get_mut(col) {
                *slot -= y_i * BigRational::from_integer(BigInt::from(coeff));
            }
        }
    }

    for (col, (&v, &b)) in vars.iter().zip(&spec.bounds).enumerate() {
        let Some(d_calc) = d_exact.get(col) else {
            continue;
        };
        if let Some(rc) = outcome.reduced_cost(v) {
            let claimed_rc =
                BigRational::from(rc.clone()) * BigRational::from_integer(sign.clone());
            if *d_calc != claimed_rc {
                return Err(fuzz::FuzzFailure::Lp(format!(
                    "reduced cost mismatch on col {col}: computed {d_calc} != claimed {claimed_rc}"
                )));
            }
        }
        let Some(xv) = x.get(col) else {
            continue;
        };
        let (has_lo, lo_val, has_hi, hi_val) = match b {
            fuzz::FuzzLpBound::Bounded { lower, upper } => (true, lower, true, upper),
            fuzz::FuzzLpBound::AtLeast(lo) => (true, lo, false, 0),
            fuzz::FuzzLpBound::AtMost(hi) => (false, 0, true, hi),
            fuzz::FuzzLpBound::Free => (false, 0, false, 0),
        };
        if d_calc.is_positive()
            && (!has_lo || *xv != BigRational::from_integer(BigInt::from(lo_val)))
        {
            return Err(fuzz::FuzzFailure::Lp(format!(
                "col {col} has positive reduced cost {d_calc} away from finite lower bound"
            )));
        }
        if d_calc.is_negative()
            && (!has_hi || *xv != BigRational::from_integer(BigInt::from(hi_val)))
        {
            return Err(fuzz::FuzzFailure::Lp(format!(
                "col {col} has negative reduced cost {d_calc} away from finite upper bound"
            )));
        }
    }

    Ok(())
}

fn verify_lp_infeasible(
    spec: &fuzz::FuzzLp,
    row_handles: &[facade_lp::Row],
    outcome: &facade_lp::Outcome,
) -> Result<(), fuzz::FuzzFailure> {
    let farkas = outcome
        .farkas()
        .ok_or_else(|| fuzz::FuzzFailure::Lp("infeasible LP missing FarkasProof".into()))?;
    let claimed_margin = BigRational::from(farkas.margin().clone());
    if !claimed_margin.is_positive() {
        return Err(fuzz::FuzzFailure::Lp(format!(
            "Farkas margin is not strictly positive: {claimed_margin}"
        )));
    }

    let mut v = vec![BigRational::zero(); row_handles.len()];
    for (rh, mult) in farkas.multipliers() {
        let slot = v.get_mut(rh.index()).ok_or_else(|| {
            fuzz::FuzzFailure::Lp(format!("Farkas row {} out of range", rh.index()))
        })?;
        *slot += BigRational::from(mult.clone());
    }

    let mut row_part = BigRational::zero();
    for (idx, (row, v_i)) in spec.rows.iter().zip(&v).enumerate() {
        if v_i.is_zero() {
            continue;
        }
        let side = if v_i.is_positive() {
            match row.range {
                domain::Range::Equal(b) | domain::Range::AtLeast(b) => b,
                domain::Range::Between(b) => b.lower(),
                domain::Range::AtMost(_) => {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "Farkas multiplier v[{idx}] > 0 uses missing lower bound on AtMost row"
                    )));
                }
            }
        } else {
            match row.range {
                domain::Range::Equal(b) | domain::Range::AtMost(b) => b,
                domain::Range::Between(b) => b.upper(),
                domain::Range::AtLeast(_) => {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "Farkas multiplier v[{idx}] < 0 uses missing upper bound on AtLeast row"
                    )));
                }
            }
        };
        row_part += v_i * BigRational::from_integer(BigInt::from(side));
    }

    let mut col_coeff = vec![BigRational::zero(); spec.bounds.len()];
    for (row, v_i) in spec.rows.iter().zip(&v) {
        if v_i.is_zero() {
            continue;
        }
        for &(col, coeff) in &row.terms {
            if let Some(slot) = col_coeff.get_mut(col) {
                *slot -= v_i * BigRational::from_integer(BigInt::from(coeff));
            }
        }
    }

    let mut col_part = BigRational::zero();
    for (col, (d_j, &b)) in col_coeff.iter().zip(&spec.bounds).enumerate() {
        if d_j.is_zero() {
            continue;
        }
        let side = if d_j.is_positive() {
            match b {
                fuzz::FuzzLpBound::Bounded { lower, .. } | fuzz::FuzzLpBound::AtLeast(lower) => {
                    lower
                }
                fuzz::FuzzLpBound::AtMost(_) | fuzz::FuzzLpBound::Free => {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "Farkas column {col} uses free lower side"
                    )));
                }
            }
        } else {
            match b {
                fuzz::FuzzLpBound::Bounded { upper, .. } | fuzz::FuzzLpBound::AtMost(upper) => {
                    upper
                }
                fuzz::FuzzLpBound::AtLeast(_) | fuzz::FuzzLpBound::Free => {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "Farkas column {col} uses free upper side"
                    )));
                }
            }
        };
        col_part += d_j * BigRational::from_integer(BigInt::from(side));
    }

    let margin = row_part + col_part;
    if !margin.is_positive() {
        return Err(fuzz::FuzzFailure::Lp(format!(
            "exact Farkas evaluation {margin} is not strictly positive"
        )));
    }

    Ok(())
}

fn verify_boxed_lp_solver(spec: &fuzz::FuzzLp) -> Result<(), fuzz::FuzzFailure> {
    let mut b = lp_solver::LpBuilder::new();
    let mut cols = Vec::with_capacity(spec.bounds.len());
    let mut col_bounds = Vec::with_capacity(spec.bounds.len());
    for &bound in &spec.bounds {
        let fuzz::FuzzLpBound::Bounded { lower, upper } = bound else {
            return Ok(());
        };
        let Ok(v) = b.add_bounded(lower, upper) else {
            return Ok(());
        };
        cols.push(v);
        col_bounds.push((lower, upper));
    }
    let mut rows = Vec::with_capacity(spec.rows.len());
    for r in &spec.rows {
        let pairs: Vec<(lp_solver::Var, i64)> = r
            .terms
            .iter()
            .filter_map(|&(c, val)| cols.get(c).map(|&v| (v, val)))
            .collect();
        let Ok(rid) = b.add_row(pairs, r.range) else {
            return Ok(());
        };
        rows.push(rid);
    }
    let obj_pairs: Vec<(lp_solver::Var, i64)> = spec
        .costs
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c != 0)
        .filter_map(|(idx, &c)| {
            let cost = if spec.sense == fuzz::FuzzSense::Maximize {
                c.saturating_neg()
            } else {
                c
            };
            cols.get(idx).map(|&v| (v, cost))
        })
        .collect();
    if b.set_objective(raw::RawSense::Minimize, obj_pairs).is_err() {
        return Ok(());
    }
    let Ok(mut solver) = b.build() else {
        return Ok(());
    };
    let outcome = solver
        .solve_with_pivots(10_000)
        .map_err(|e| fuzz::FuzzFailure::Lp(format!("LpSolver error: {e}")))?;

    match outcome.verdict() {
        lp_solver::LpVerdict::Optimal => {
            let obj = outcome
                .objective()
                .ok_or_else(|| fuzz::FuzzFailure::Lp("boxed LpSolver missing objective".into()))?;
            let bound = outcome
                .bound()
                .ok_or_else(|| fuzz::FuzzFailure::Lp("boxed LpSolver missing bound".into()))?;
            if bound > obj {
                return Err(fuzz::FuzzFailure::Lp(format!(
                    "boxed LpSolver bound {bound} exceeds objective {obj}"
                )));
            }
            let mut x = Vec::with_capacity(cols.len());
            for (idx, (&v, &(lower, upper))) in cols.iter().zip(&col_bounds).enumerate() {
                let xv = outcome.primal(v).ok_or_else(|| {
                    fuzz::FuzzFailure::Lp(format!("boxed LpSolver missing primal for var {idx}"))
                })?;
                let xr = xv.to_big_rational();
                if xr < BigRational::from_integer(BigInt::from(lower))
                    || xr > BigRational::from_integer(BigInt::from(upper))
                {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "boxed col {idx} primal {xr} outside [{lower}, {upper}]"
                    )));
                }
                x.push(xr);
            }
            for (ridx, row) in spec.rows.iter().enumerate() {
                let mut act = BigRational::zero();
                for &(c, val) in &row.terms {
                    if let Some(xv) = x.get(c) {
                        act += xv * BigRational::from_integer(BigInt::from(val));
                    }
                }
                let ok = match row.range {
                    domain::Range::Equal(rhs) => {
                        act == BigRational::from_integer(BigInt::from(rhs))
                    }
                    domain::Range::AtLeast(lo) => {
                        act >= BigRational::from_integer(BigInt::from(lo))
                    }
                    domain::Range::AtMost(hi) => act <= BigRational::from_integer(BigInt::from(hi)),
                    domain::Range::Between(b) => {
                        act >= BigRational::from_integer(BigInt::from(b.lower()))
                            && act <= BigRational::from_integer(BigInt::from(b.upper()))
                    }
                };
                if !ok {
                    return Err(fuzz::FuzzFailure::Lp(format!(
                        "boxed row {ridx} activity {act} violates {:?}",
                        row.range
                    )));
                }
            }
            let mut calc_obj = BigRational::zero();
            for (xv, &cost) in x.iter().zip(&spec.costs) {
                let c = if spec.sense == fuzz::FuzzSense::Maximize {
                    cost.saturating_neg()
                } else {
                    cost
                };
                calc_obj += xv * BigRational::from_integer(BigInt::from(c));
            }
            if calc_obj != obj.to_big_rational() {
                return Err(fuzz::FuzzFailure::Lp(format!(
                    "boxed computed objective {calc_obj} != reported {obj}"
                )));
            }
        }
        lp_solver::LpVerdict::Infeasible => {
            let farkas = outcome.farkas().ok_or_else(|| {
                fuzz::FuzzFailure::Lp("boxed Infeasible missing FarkasProof".into())
            })?;
            let claimed = farkas.margin().to_big_rational();
            if !claimed.is_positive() {
                return Err(fuzz::FuzzFailure::Lp(format!(
                    "boxed Farkas margin not positive: {claimed}"
                )));
            }
            let mut mults = vec![BigRational::zero(); rows.len()];
            for (rh, coeff) in farkas.multipliers() {
                let slot = mults.get_mut(rh.index()).ok_or_else(|| {
                    fuzz::FuzzFailure::Lp(format!("boxed Farkas row {} out of range", rh.index()))
                })?;
                *slot += coeff.to_big_rational();
            }
            let mut row_part = BigRational::zero();
            let mut col_coeff = vec![BigRational::zero(); col_bounds.len()];
            for (row, v_i) in spec.rows.iter().zip(&mults) {
                if v_i.is_zero() {
                    continue;
                }
                let side = if v_i.is_positive() {
                    match row.range {
                        domain::Range::Equal(v) | domain::Range::AtLeast(v) => v,
                        domain::Range::Between(b) => b.lower(),
                        domain::Range::AtMost(_) => {
                            return Err(fuzz::FuzzFailure::Lp(
                                "boxed Farkas multiplier > 0 uses missing lower bound".into(),
                            ));
                        }
                    }
                } else {
                    match row.range {
                        domain::Range::Equal(v) | domain::Range::AtMost(v) => v,
                        domain::Range::Between(b) => b.upper(),
                        domain::Range::AtLeast(_) => {
                            return Err(fuzz::FuzzFailure::Lp(
                                "boxed Farkas multiplier < 0 uses missing upper bound".into(),
                            ));
                        }
                    }
                };
                row_part += v_i * BigRational::from_integer(BigInt::from(side));
                for &(c, val) in &row.terms {
                    if let Some(slot) = col_coeff.get_mut(c) {
                        *slot -= v_i * BigRational::from_integer(BigInt::from(val));
                    }
                }
            }
            let mut col_part = BigRational::zero();
            for (d_j, &(lower, upper)) in col_coeff.iter().zip(&col_bounds) {
                if d_j.is_positive() {
                    col_part += d_j * BigRational::from_integer(BigInt::from(lower));
                } else if d_j.is_negative() {
                    col_part += d_j * BigRational::from_integer(BigInt::from(upper));
                }
            }
            let margin = row_part + col_part;
            if !margin.is_positive() {
                return Err(fuzz::FuzzFailure::Lp(format!(
                    "boxed exact Farkas margin {margin} not positive"
                )));
            }
        }
        _ => {}
    }

    Ok(())
}

fn lp_to_raw(spec: &fuzz::FuzzLp) -> Result<(raw::RawModel, Vec<(bool, bool)>), fuzz::FuzzFailure> {
    let d = decimal::Decimal::integer;
    let mut cols = Vec::with_capacity(spec.bounds.len());
    let mut free = Vec::with_capacity(spec.bounds.len());
    for (idx, &b) in spec.bounds.iter().enumerate() {
        let (lo, hi, flags) = match b {
            fuzz::FuzzLpBound::Bounded { lower, upper } => (lower, upper, (false, false)),
            fuzz::FuzzLpBound::AtLeast(lo) => (lo, facade_model::Bounds::MAX, (false, true)),
            fuzz::FuzzLpBound::AtMost(hi) => (facade_model::Bounds::MIN, hi, (true, false)),
            fuzz::FuzzLpBound::Free => (
                facade_model::Bounds::MIN,
                facade_model::Bounds::MAX,
                (true, true),
            ),
        };
        cols.push(raw::RawColumn::new(
            format!("x{idx}"),
            raw::RawVarKind::Continuous,
            raw::RawBounds::new(Some(d(lo)), Some(d(hi))),
        ));
        free.push(flags);
    }
    let mut rows = Vec::with_capacity(spec.rows.len());
    for (idx, r) in spec.rows.iter().enumerate() {
        let terms: Vec<_> = r.terms.iter().map(|&(c, v)| (c, d(v))).collect();
        let (lo, hi) = r.range.bounds();
        let row = raw::RawRow::new(format!("r{idx}"), terms, lo.map(d), hi.map(d))
            .map_err(|e| fuzz::FuzzFailure::Lp(format!("invalid fuzz row: {e}")))?;
        rows.push(row);
    }
    let obj_terms: Vec<_> = spec
        .costs
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c != 0)
        .map(|(idx, &c)| {
            (
                idx,
                d(if spec.sense == fuzz::FuzzSense::Maximize {
                    c.saturating_neg()
                } else {
                    c
                }),
            )
        })
        .collect();
    let model = raw::RawModel::new(
        "fuzz_lp",
        cols,
        rows,
        vec![raw::RawObjective::minimize("obj", obj_terms)],
    )
    .map_err(|e| fuzz::FuzzFailure::Lp(format!("invalid fuzz model: {e}")))?;

    Ok((model, free))
}
