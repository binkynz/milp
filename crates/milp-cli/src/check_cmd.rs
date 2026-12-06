//! Exact solution checking (`milp check`) via `milp::check` + `milp_format::sol` and VIPR
//! proof verification (`milp verify`) via `milp::certificate::verify_vipr`.

use std::collections::BTreeSet;
use std::fs;
use std::process::ExitCode;

use milp::{certificate, check, exact, mps as facade_mps};
use milp_exact::number;
use milp_format::{mps, sol};
/// Executes `milp check <file> <solution>`.
pub fn run_check(args: crate::CheckArgs) -> Result<ExitCode, crate::CliError> {
    let loaded =
        facade_mps::load_file(&args.file).map_err(|e| crate::CliError::Mps(e.to_string()))?;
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
    let mode = if args.relaxed {
        check::CheckMode::Relaxed
    } else {
        check::CheckMode::Integral
    };

    match check::check_mps_point(&loaded, &point, mode) {
        Ok(objs) => {
            let obj = objs.first().cloned().unwrap_or_else(exact::Rational::zero);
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

    let mut err = match certificate::verify_vipr(&proof_text) {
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
    let mut lines = proof
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('%'));
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("VAR") {
            let count = rest.trim().parse::<usize>().ok()?;
            if count != file.columns().len() {
                return Some(format!(
                    "VIPR VAR count {count} does not match MPS column count {}",
                    file.columns().len()
                ));
            }
        } else if line == "OBJ" {
            let sense_line = lines.next()?;
            let expected = match file.sense() {
                mps::Sense::Minimise => "min",
                mps::Sense::Maximise => "max",
            };
            if sense_line != expected {
                return Some(format!(
                    "VIPR objective sense '{sense_line}' does not match MPS sense '{expected}'"
                ));
            }
            break;
        }
    }

    None
}

fn core_to_facade_rational(val: &number::Rational) -> Result<exact::Rational, crate::CliError> {
    if let Some((num, den)) = val.as_ratio_i128() {
        return exact::Rational::new(num, den)
            .map_err(|e| crate::CliError::Solution(format!("converting rational {val}: {e}")));
    }

    val.to_string()
        .parse::<exact::Rational>()
        .map_err(|e| crate::CliError::Solution(format!("converting rational {val}: {e}")))
}
