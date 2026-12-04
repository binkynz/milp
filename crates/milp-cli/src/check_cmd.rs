//! Exact solution checking (`milp check`), VIPR proof verification (`milp verify`), and exact
//! `.sol` / `.json` solution file reading and writing.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read as _;
use std::path::Path;
use std::process::ExitCode;
use std::str::FromStr as _;

use flate2::read::GzDecoder;
use num_rational::BigRational;
use num_traits::Zero as _;
use serde::{Deserialize, Serialize};

use milp_exact::decimal;
use milp_format::entry;
use milp_format::mps;
use milp_format::vipr::checker as vipr_checker;
use milp_testkit::checker;

use crate::{CheckArgs, VerifyArgs};

/// Parsed solution vector and optional claimed objective value.
#[derive(Clone, Debug)]
pub struct ParsedSolution {
    pub claimed_objective: Option<BigRational>,
    pub assignments: BTreeMap<String, BigRational>,
}

#[derive(Serialize)]
struct CheckJson {
    file: String,
    solution: String,
    valid: bool,
    objective: Option<String>,
    claimed_objective: Option<String>,
    error: Option<String>,
}

#[derive(Serialize)]
struct VerifyJson {
    file: String,
    proof: String,
    valid: bool,
    error: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct JsonSolutionFile {
    objective: Option<String>,
    values: BTreeMap<String, String>,
}

/// Executes `milp check <file> <solution>`.
pub fn run_check(args: CheckArgs) -> Result<ExitCode, String> {
    let parsed_mps = mps::Mps::read(&args.file)
        .map_err(|e| format!("reading MPS {}: {e}", args.file.display()))?;
    let sol = read_solution_file(&args.solution)?;

    let mut values = Vec::with_capacity(parsed_mps.columns().len());
    let mut known_cols = BTreeMap::new();
    for (idx, col) in parsed_mps.columns().iter().enumerate() {
        known_cols.insert(col.name.as_str(), idx);
        let val = sol
            .assignments
            .get(&col.name)
            .cloned()
            .unwrap_or_else(BigRational::zero);
        values.push(val);
    }
    for (name, val) in &sol.assignments {
        if !known_cols.contains_key(name.as_str()) && !val.is_zero() {
            let err = format!("unknown nonzero variable '{name}' = {val} in solution");
            return finish_check(&args, None, sol.claimed_objective.as_ref(), Some(err));
        }
    }

    let integrality = if args.relaxed {
        entry::Integrality::Relaxed
    } else {
        entry::Integrality::Kept
    };
    let checker = checker::MpsChecker::new(&parsed_mps);
    match checker.check_feasible_with_integrality(&values, integrality) {
        Ok(obj) => {
            if let Some(claimed) = &sol.claimed_objective
                && *claimed != obj
            {
                let err = format!("claimed objective {claimed} differs from recomputed {obj}");
                return finish_check(&args, Some(&obj), Some(claimed), Some(err));
            }
            finish_check(&args, Some(&obj), sol.claimed_objective.as_ref(), None)
        }
        Err(rej) => finish_check(
            &args,
            None,
            sol.claimed_objective.as_ref(),
            Some(rej.to_string()),
        ),
    }
}

fn finish_check(
    args: &CheckArgs,
    objective: Option<&BigRational>,
    claimed: Option<&BigRational>,
    error: Option<String>,
) -> Result<ExitCode, String> {
    let valid = error.is_none();
    if args.json {
        let doc = CheckJson {
            file: args.file.display().to_string(),
            solution: args.solution.display().to_string(),
            valid,
            objective: objective.map(ToString::to_string),
            claimed_objective: claimed.map(ToString::to_string),
            error,
        };
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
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
pub fn run_verify(args: VerifyArgs) -> Result<ExitCode, String> {
    let parsed_mps = mps::Mps::read(&args.file)
        .map_err(|e| format!("reading MPS {}: {e}", args.file.display()))?;
    let proof_text = fs::read_to_string(&args.proof)
        .map_err(|e| format!("reading proof {}: {e}", args.proof.display()))?;

    let mut err = match vipr_checker::Checker::new(&proof_text).check() {
        vipr_checker::Verdict::Accepted => None,
        vipr_checker::Verdict::Rejected(reason) => Some(reason),
    };

    // Cross-check the VIPR VAR/OBJ header against the MPS problem's column count and sense.
    if err.is_none() {
        err = verify_vipr_matches_mps(&parsed_mps, &proof_text);
    }

    let valid = err.is_none();
    if args.json {
        let doc = VerifyJson {
            file: args.file.display().to_string(),
            proof: args.proof.display().to_string(),
            valid,
            error: err,
        };
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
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

/// Writes an exact solution to `path` (`.json` if extension is `json`, otherwise `.sol`).
pub fn write_solution_file(
    path: &Path,
    objective: Option<&BigRational>,
    assignments: &[(String, BigRational)],
) -> Result<(), String> {
    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        let doc = JsonSolutionFile {
            objective: objective.map(ToString::to_string),
            values: assignments
                .iter()
                .map(|(k, v)| (k.clone(), v.to_string()))
                .collect(),
        };
        let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
        return fs::write(path, format!("{text}\n"))
            .map_err(|e| format!("writing {}: {e}", path.display()));
    }

    let mut out = String::new();
    if let Some(obj) = objective {
        out.push_str(&format!("=obj= {obj}\n"));
    }
    for (name, val) in assignments {
        if !val.is_zero() {
            out.push_str(&format!("{name} {val}\n"));
        }
    }
    fs::write(path, out).map_err(|e| format!("writing {}: {e}", path.display()))
}

/// Reads an exact solution from `.sol`, `.sol.gz`, or `.json`.
pub fn read_solution_file(path: &Path) -> Result<ParsedSolution, String> {
    let text = if path.extension().and_then(|e| e.to_str()) == Some("gz") {
        let bytes = fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let mut s = String::new();
        GzDecoder::new(bytes.as_slice())
            .read_to_string(&mut s)
            .map_err(|e| format!("decompressing {}: {e}", path.display()))?;
        s
    } else {
        fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?
    };

    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        let doc: JsonSolutionFile = serde_json::from_str(&text)
            .map_err(|e| format!("parsing JSON solution {}: {e}", path.display()))?;
        let claimed_objective = doc
            .objective
            .as_deref()
            .map(parse_exact_number)
            .transpose()?;
        let mut assignments = BTreeMap::new();
        for (name, raw) in doc.values {
            assignments.insert(name, parse_exact_number(&raw)?);
        }
        return Ok(ParsedSolution {
            claimed_objective,
            assignments,
        });
    }

    let mut claimed_objective = None;
    let mut assignments = BTreeMap::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(name) = parts.next() else {
            continue;
        };
        let Some(raw) = parts.next() else {
            return Err(format!(
                "{}:{}: expected `<name> <value>`",
                path.display(),
                idx + 1
            ));
        };
        if name == "=obj=" {
            claimed_objective = Some(parse_exact_number(raw)?);
        } else if name.starts_with('=') {
            continue;
        } else {
            assignments.insert(name.to_owned(), parse_exact_number(raw)?);
        }
    }

    Ok(ParsedSolution {
        claimed_objective,
        assignments,
    })
}

/// Parses an exact rational (`p/q`) or decimal (`-12.34e-5`) number into [`BigRational`].
pub fn parse_exact_number(raw: &str) -> Result<BigRational, String> {
    let trimmed = raw.trim();
    if trimmed.contains('/') {
        return BigRational::from_str(trimmed)
            .map_err(|_| format!("invalid rational value '{trimmed}'"));
    }
    trimmed
        .parse::<decimal::Decimal>()
        .map(|d| d.rational())
        .map_err(|_| format!("invalid decimal value '{trimmed}'"))
}
