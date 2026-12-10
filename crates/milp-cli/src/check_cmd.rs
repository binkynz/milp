//! Exact solution checking (`milp check`) via `milp::check` + `milp_format::sol` and VIPR
//! proof verification (`milp verify`) via `milp::certificate::verify_vipr_str`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use milp::{certificate, check, exact, mps as facade_mps};
use milp_exact::number;
use milp_format::vipr as format_vipr;
use milp_format::{mps, sol};

/// Executes `milp check <file> <solution>`.
pub fn run_check(args: crate::CheckArgs) -> Result<ExitCode, crate::CliError> {
    let loaded = load_mps_for_check(&args.file, args.relaxed)?;
    let record = sol::read_file(&args.solution).map_err(|e| {
        crate::CliError::Solution(format!("reading solution {}: {e}", args.solution.display()))
    })?;

    let mut point = vec![exact::Rational::zero(); loaded.num_vars()];
    let mut known_names = BTreeSet::new();
    for (name, var) in loaded.vars() {
        known_names.insert(name.to_owned());
        if let Some(raw_val) = record.values.get(name) {
            let val = core_to_facade_rational(raw_val)?;
            if let Some(slot) = point.get_mut(var.index()) {
                *slot = val;
            }
        }
    }

    for (name, val) in &record.values {
        if !known_names.contains(name) && !val.is_zero() {
            let err = format!("unknown nonzero variable '{name}' = {val} in solution");
            let claimed = record
                .objective
                .as_ref()
                .map(core_to_facade_rational)
                .transpose()?;
            return finish_check(&args, None, claimed.as_ref(), Some(err));
        }
    }

    let claimed = record
        .objective
        .as_ref()
        .map(core_to_facade_rational)
        .transpose()?;
    let Some(built) = loaded.model() else {
        return finish_check(
            &args,
            None,
            claimed.as_ref(),
            Some("loaded MPS model is trivially infeasible at load time".to_owned()),
        );
    };
    let mode = if args.relaxed {
        check::CheckMode::Relaxed
    } else {
        check::CheckMode::Integral
    };

    match check::check_point(built, &point, mode) {
        Ok(report) => {
            let obj = report
                .objectives
                .first()
                .cloned()
                .unwrap_or_else(exact::Rational::zero);
            if let Some(claimed_obj) = &claimed
                && *claimed_obj != obj
            {
                let err = format!("claimed objective {claimed_obj} differs from recomputed {obj}");
                return finish_check(&args, Some(&obj), Some(claimed_obj), Some(err));
            }
            finish_check(&args, Some(&obj), claimed.as_ref(), None)
        }
        Err(violation) => finish_check(&args, None, claimed.as_ref(), Some(violation.to_string())),
    }
}

fn load_mps_for_check(
    path: &Path,
    relaxed: bool,
) -> Result<facade_mps::LoadedMps, crate::CliError> {
    if !relaxed {
        return facade_mps::load_file(path).map_err(|e| crate::CliError::Mps(e.to_string()));
    }

    let parsed = mps::Mps::read(path)
        .map_err(|e| crate::CliError::Mps(format!("reading MPS {}: {e}", path.display())))?;
    if !parsed.has_integers() {
        return facade_mps::load_file(path).map_err(|e| crate::CliError::Mps(e.to_string()));
    }

    let text = parsed.relax_integrality().text().map_err(|e| {
        crate::CliError::Mps(format!("formatting relaxed MPS {}: {e}", path.display()))
    })?;

    facade_mps::load_str(&text).map_err(|e| crate::CliError::Mps(e.to_string()))
}

fn finish_check(
    args: &crate::CheckArgs,
    objective: Option<&exact::Rational>,
    claimed: Option<&exact::Rational>,
    error: Option<String>,
) -> Result<ExitCode, crate::CliError> {
    let valid = error.is_none();
    if args.json {
        let doc = serde_json::json!({
            "file": args.file.display().to_string(),
            "solution": args.solution.display().to_string(),
            "valid": valid,
            "objective": objective.map(ToString::to_string),
            "claimed_objective": claimed.map(ToString::to_string),
            "error": error,
        });
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| crate::CliError::Format(format!("serializing JSON output: {e}")))?;
        println!("{text}");
    } else if valid {
        println!(
            "check: VALID (exact objective = {})",
            objective.map_or_else(|| "0".to_owned(), ToString::to_string)
        );
    } else if let Some(msg) = error {
        println!("check: INVALID ({msg})");
    }

    Ok(if valid {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

/// Executes `milp verify <file> <proof.vipr>`.
pub fn run_verify(args: crate::VerifyArgs) -> Result<ExitCode, crate::CliError> {
    let parsed_mps = mps::Mps::read(&args.file)
        .map_err(|e| crate::CliError::Mps(format!("reading MPS {}: {e}", args.file.display())))?;
    let proof_text = fs::read_to_string(&args.proof).map_err(|source| crate::CliError::Io {
        path: args.proof.display().to_string(),
        source,
    })?;

    let mut err = match certificate::verify_vipr_str(&proof_text) {
        Ok(()) => None,
        Err(e) => Some(e.to_string()),
    };

    // Cross-check the VIPR VAR/OBJ header against the MPS problem's column count and sense.
    if err.is_none() {
        err = verify_vipr_matches_mps(&parsed_mps, &proof_text);
    }

    let valid = err.is_none();
    if args.json {
        let doc = serde_json::json!({
            "file": args.file.display().to_string(),
            "proof": args.proof.display().to_string(),
            "valid": valid,
            "error": err,
        });
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| crate::CliError::Format(format!("serializing JSON output: {e}")))?;
        println!("{text}");
    } else if valid {
        println!("verify: ACCEPTED");
    } else if let Some(reason) = err {
        println!("verify: REJECTED ({reason})");
    }

    Ok(if valid {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn verify_vipr_matches_mps(file: &mps::Mps, proof: &str) -> Option<String> {
    let header = match format_vipr::checker::Checker::new(proof).parse_problem() {
        Ok(h) => h,
        Err(e) => return Some(format!("failed to parse VIPR problem header: {e}")),
    };

    if !file.constant().is_zero() {
        return Some(format!(
            "MPS objective has nonzero constant offset {}; standalone VIPR header requires 0 offset",
            file.constant()
        ));
    }

    let expected_cols = file.columns().len();
    if header.variables.len() != expected_cols {
        return Some(format!(
            "VIPR VAR count {} does not match MPS column count {expected_cols}",
            header.variables.len()
        ));
    }

    let canonical_names = header
        .variables
        .iter()
        .enumerate()
        .all(|(idx, name)| name == &format!("x{idx}"));
    if !canonical_names {
        for (idx, (vipr_name, col)) in header
            .variables
            .iter()
            .zip(file.columns().iter())
            .enumerate()
        {
            if vipr_name != &col.name {
                return Some(format!(
                    "VIPR variable {idx} name '{vipr_name}' does not match MPS column '{}'",
                    col.name
                ));
            }
        }
    }

    let expected_ints: BTreeSet<usize> = file.integer_indices().into_iter().collect();
    if header.integer != expected_ints {
        return Some(format!(
            "VIPR INT variables {:?} do not match MPS integer variables {expected_ints:?}",
            header.integer
        ));
    }

    let obj_row = file.objective();
    let mut mps_obj: BTreeMap<usize, number::Rational> = BTreeMap::new();
    let mut row_terms: Vec<BTreeMap<usize, number::Rational>> =
        vec![BTreeMap::new(); file.rows().len()];
    for (col_idx, col) in file.columns().iter().enumerate() {
        for entry in &col.entries {
            let val = number::Rational::from_decimal(&entry.value);
            if val.is_zero() {
                continue;
            }
            if Some(entry.row) == obj_row {
                let slot = mps_obj
                    .entry(col_idx)
                    .or_insert_with(number::Rational::zero);
                *slot = &*slot + &val;
            }
            if let Some(map) = row_terms.get_mut(entry.row) {
                let slot = map.entry(col_idx).or_insert_with(number::Rational::zero);
                *slot = &*slot + &val;
            }
        }
    }
    mps_obj.retain(|_, v| !v.is_zero());

    let vipr_obj = header.objective_rationals();
    match (file.sense(), header.sense) {
        (mps::Sense::Minimise, format_vipr::checker::Sense::Maximise) => {
            return Some("VIPR objective sense 'max' does not match MPS sense 'min'".to_owned());
        }
        (mps::Sense::Minimise, format_vipr::checker::Sense::Minimise) => {
            if vipr_obj != mps_obj {
                return Some("VIPR objective coefficients do not match MPS objective".to_owned());
            }
        }
        (mps::Sense::Maximise, format_vipr::checker::Sense::Minimise) => {
            let negated_obj: BTreeMap<usize, number::Rational> = mps_obj
                .iter()
                .map(|(&col, coeff)| (col, coeff.negated()))
                .collect();
            if vipr_obj != negated_obj {
                return Some(
                    "VIPR minimized objective coefficients do not match negated MPS MAXIMIZE objective"
                        .to_owned(),
                );
            }
        }
        (mps::Sense::Maximise, format_vipr::checker::Sense::Maximise) => {
            if vipr_obj != mps_obj {
                return Some(
                    "VIPR maximized objective coefficients do not match MPS MAXIMIZE objective"
                        .to_owned(),
                );
            }
        }
    }

    let boxes = match file.boxes() {
        Ok(b) => b,
        Err(e) => return Some(format!("resolving MPS column bounds: {e}")),
    };
    let sides = match file.sides() {
        Ok(s) => s,
        Err(e) => return Some(format!("resolving MPS row sides: {e}")),
    };

    type CanonicalCon = (i8, number::Rational, BTreeMap<usize, number::Rational>);
    let mut vipr_counts: BTreeMap<CanonicalCon, usize> = BTreeMap::new();
    for con in header.constraint_rationals() {
        *vipr_counts.entry(con).or_insert(0) += 1;
    }

    let mut mps_counts: BTreeMap<CanonicalCon, usize> = BTreeMap::new();
    for (col_idx, (lo_opt, hi_opt)) in boxes.into_iter().enumerate() {
        let mut unit = BTreeMap::new();
        unit.insert(col_idx, number::Rational::from(1_i64));
        if let (Some(lo), Some(hi)) = (&lo_opt, &hi_opt) {
            let lo_r = number::Rational::from_decimal(lo);
            let hi_r = number::Rational::from_decimal(hi);
            if lo_r == hi_r && vipr_counts.contains_key(&(0, lo_r.clone(), unit.clone())) {
                *mps_counts.entry((0, lo_r, unit)).or_insert(0) += 1;
                continue;
            }
        }
        if let Some(lo) = lo_opt {
            *mps_counts
                .entry((1, number::Rational::from_decimal(&lo), unit.clone()))
                .or_insert(0) += 1;
        }
        if let Some(hi) = hi_opt {
            *mps_counts
                .entry((-1, number::Rational::from_decimal(&hi), unit))
                .or_insert(0) += 1;
        }
    }

    for (row_idx, (row, (lo_opt, hi_opt))) in file.rows().iter().zip(sides).enumerate() {
        if row.kind == mps::Kind::Free {
            continue;
        }
        let mut terms = row_terms.get(row_idx).cloned().unwrap_or_default();
        terms.retain(|_, v| !v.is_zero());
        match (lo_opt, hi_opt) {
            (Some(lo), Some(hi)) => {
                let lo_r = number::Rational::from_decimal(&lo);
                let hi_r = number::Rational::from_decimal(&hi);
                if lo_r == hi_r {
                    *mps_counts.entry((0, lo_r, terms)).or_insert(0) += 1;
                } else {
                    *mps_counts.entry((1, lo_r, terms.clone())).or_insert(0) += 1;
                    *mps_counts.entry((-1, hi_r, terms)).or_insert(0) += 1;
                }
            }
            (Some(lo), None) => {
                *mps_counts
                    .entry((1, number::Rational::from_decimal(&lo), terms))
                    .or_insert(0) += 1;
            }
            (None, Some(hi)) => {
                *mps_counts
                    .entry((-1, number::Rational::from_decimal(&hi), terms))
                    .or_insert(0) += 1;
            }
            (None, None) => {}
        }
    }

    if vipr_counts != mps_counts {
        return Some(
            "VIPR CON constraints and variable bounds do not match the MPS formulation".to_owned(),
        );
    }

    None
}

fn core_to_facade_rational(val: &number::Rational) -> Result<exact::Rational, crate::CliError> {
    if let Some((num, den)) = val.as_ratio_i128() {
        return exact::Rational::new(num, den)
            .map_err(|e| crate::CliError::Solution(format!("converting rational {val}: {e}")));
    }

    Ok(exact::Rational::from_big(val.to_big_rational()))
}

#[cfg(test)]
mod tests {
    use milp_exact::number;
    use milp_format::mps;

    use crate::check_cmd;

    #[test]
    fn rational_conversion_roundtrips_small_and_large_fractions() {
        let small = number::Rational::new(7, 3).expect("7/3");
        let converted = check_cmd::core_to_facade_rational(&small).expect("converts");
        assert_eq!(converted.to_string(), "7/3");
    }

    #[test]
    fn verify_vipr_matches_mps_rejects_mismatched_var_count() {
        let raw = "\
NAME          TINY
ROWS
 N  OBJ
 L  R1
COLUMNS
    X         OBJ       1   R1        1
RHS
    RHS1      R1        2
ENDATA
";
        let parsed = mps::Mps::parse(raw).expect("parses");
        let bad_vipr = "VER 1.0\nVAR 2 x0 x1\nINT 0\nOBJ min\n1 0 1\nCON 0 0\n";
        let err = check_cmd::verify_vipr_matches_mps(&parsed, bad_vipr);
        assert!(err.is_some());
    }
}
