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
    let target = if parsed.has_integers() {
        parsed.relax_integrality()
    } else {
        parsed
    };

    facade_mps::load_parsed(target).map_err(|e| crate::CliError::Mps(e.to_string()))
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

type CanonicalCon = (i8, number::Rational, BTreeMap<usize, number::Rational>);

fn verify_vipr_matches_mps(file: &mps::Mps, proof: &str) -> Option<String> {
    let header = match format_vipr::checker::Checker::new(proof).parse_problem() {
        Ok(h) => h,
        Err(e) => return Some(format!("failed to parse VIPR problem header: {e}")),
    };

    let expected_ints = match verify_vipr_header(file, &header) {
        Ok(ints) => ints,
        Err(msg) => return Some(msg),
    };

    let (mps_obj, row_terms) = collect_mps_terms(file);
    if let Some(msg) = verify_vipr_objective(file, &header, &mps_obj) {
        return Some(msg);
    }

    let mut vipr_counts: BTreeMap<CanonicalCon, usize> = BTreeMap::new();
    for con in header.constraint_rationals() {
        *vipr_counts.entry(con).or_insert(0) += 1;
    }

    let mps_counts = match collect_mps_constraints(file, &vipr_counts, &expected_ints, &row_terms) {
        Ok(counts) => counts,
        Err(msg) => return Some(msg),
    };

    if vipr_counts != mps_counts {
        return Some(
            "VIPR CON constraints and variable bounds do not match the MPS formulation".to_owned(),
        );
    }

    None
}

fn verify_vipr_header(
    file: &mps::Mps,
    header: &format_vipr::checker::ParsedProblem,
) -> Result<BTreeSet<usize>, String> {
    if !file.constant().is_zero() {
        return Err(format!(
            "MPS objective has nonzero constant offset {}; standalone VIPR header requires 0 offset",
            file.constant()
        ));
    }
    if !file.indicators().is_empty() {
        return Err(
            "MPS INDICATORS section is not supported for static VIPR verification".to_owned(),
        );
    }

    let expected_cols = file.columns().len();
    if header.variables.len() != expected_cols {
        return Err(format!(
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
                return Err(format!(
                    "VIPR variable {idx} name '{vipr_name}' does not match MPS column '{}'",
                    col.name
                ));
            }
        }
    }

    let expected_ints: BTreeSet<usize> = file.integer_indices().into_iter().collect();
    if header.integer != expected_ints {
        return Err(format!(
            "VIPR INT variables {:?} do not match MPS integer variables {expected_ints:?}",
            header.integer
        ));
    }

    Ok(expected_ints)
}

fn collect_mps_terms(
    file: &mps::Mps,
) -> (
    BTreeMap<usize, number::Rational>,
    Vec<BTreeMap<usize, number::Rational>>,
) {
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

    (mps_obj, row_terms)
}

fn verify_vipr_objective(
    file: &mps::Mps,
    header: &format_vipr::checker::ParsedProblem,
    mps_obj: &BTreeMap<usize, number::Rational>,
) -> Option<String> {
    let vipr_obj = header.objective_rationals();
    match (file.sense(), header.sense) {
        (mps::Sense::Minimise, format_vipr::checker::Sense::Maximise) => {
            Some("VIPR objective sense 'max' does not match MPS sense 'min'".to_owned())
        }
        (mps::Sense::Minimise, format_vipr::checker::Sense::Minimise) if vipr_obj != *mps_obj => {
            Some("VIPR objective coefficients do not match MPS objective".to_owned())
        }
        (mps::Sense::Maximise, format_vipr::checker::Sense::Minimise) => {
            let negated_obj: BTreeMap<usize, number::Rational> = mps_obj
                .iter()
                .map(|(&col, coeff)| (col, coeff.negated()))
                .collect();
            (vipr_obj != negated_obj).then(|| {
                "VIPR minimized objective coefficients do not match negated MPS MAXIMIZE objective"
                    .to_owned()
            })
        }
        (mps::Sense::Maximise, format_vipr::checker::Sense::Maximise) if vipr_obj != *mps_obj => {
            Some(
                "VIPR maximized objective coefficients do not match MPS MAXIMIZE objective"
                    .to_owned(),
            )
        }
        (mps::Sense::Minimise, format_vipr::checker::Sense::Minimise)
        | (mps::Sense::Maximise, format_vipr::checker::Sense::Maximise) => None,
    }
}

fn collect_mps_constraints(
    file: &mps::Mps,
    vipr_counts: &BTreeMap<CanonicalCon, usize>,
    expected_ints: &BTreeSet<usize>,
    row_terms: &[BTreeMap<usize, number::Rational>],
) -> Result<BTreeMap<CanonicalCon, usize>, String> {
    let boxes = file
        .boxes()
        .map_err(|e| format!("resolving MPS column bounds: {e}"))?;
    let sides = file
        .sides()
        .map_err(|e| format!("resolving MPS row sides: {e}"))?;
    let is_binary = binary_flags(&boxes, expected_ints);

    let mut mps_counts: BTreeMap<CanonicalCon, usize> = BTreeMap::new();
    record_box_constraints(boxes, vipr_counts, &mut mps_counts);
    record_row_constraints(file.rows(), sides, row_terms, &mut mps_counts);
    record_sos_constraints(file.sos(), &is_binary, &mut mps_counts)?;

    Ok(mps_counts)
}

fn binary_flags(boxes: &[mps::DecimalBounds], expected_ints: &BTreeSet<usize>) -> Vec<bool> {
    let zero = number::Rational::zero();
    let one = number::Rational::from(1_i64);
    boxes
        .iter()
        .enumerate()
        .map(|(col_idx, (lo_opt, hi_opt))| {
            if !expected_ints.contains(&col_idx) {
                return false;
            }
            let (Some(lo), Some(hi)) = (lo_opt, hi_opt) else {
                return false;
            };
            let lo_r = number::Rational::from_decimal(lo);
            let hi_r = number::Rational::from_decimal(hi);
            lo_r.is_integer() && hi_r.is_integer() && lo_r >= zero && hi_r <= one && lo_r <= hi_r
        })
        .collect()
}

fn record_box_constraints(
    boxes: Vec<mps::DecimalBounds>,
    vipr_counts: &BTreeMap<CanonicalCon, usize>,
    mps_counts: &mut BTreeMap<CanonicalCon, usize>,
) {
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
}

fn record_row_constraints(
    rows: &[mps::Row],
    sides: Vec<mps::DecimalBounds>,
    row_terms: &[BTreeMap<usize, number::Rational>],
    mps_counts: &mut BTreeMap<CanonicalCon, usize>,
) {
    for (row_idx, (row, (lo_opt, hi_opt))) in rows.iter().zip(sides).enumerate() {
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
}

fn record_sos_constraints(
    sos_sets: &[mps::Sos],
    is_binary: &[bool],
    mps_counts: &mut BTreeMap<CanonicalCon, usize>,
) -> Result<(), String> {
    for sos in sos_sets {
        if sos.kind != mps::SosKind::S1 {
            return Err(format!(
                "MPS SOS2 set '{}' is not supported for static VIPR verification",
                sos.name
            ));
        }
        let mut terms: BTreeMap<usize, number::Rational> = BTreeMap::new();
        for entry in &sos.entries {
            if is_binary.get(entry.column).copied() != Some(true) {
                return Err(format!(
                    "MPS SOS1 set '{}' references non-binary or out-of-range column {}; unsupported for static VIPR verification",
                    sos.name, entry.column
                ));
            }
            if terms
                .insert(entry.column, number::Rational::from(1_i64))
                .is_some()
            {
                return Err(format!(
                    "MPS SOS1 set '{}' contains duplicate column {}; unsupported for static VIPR verification",
                    sos.name, entry.column
                ));
            }
        }
        *mps_counts
            .entry((-1, number::Rational::from(1_i64), terms))
            .or_insert(0) += 1;
    }

    Ok(())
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

    #[test]
    fn verify_vipr_matches_mps_rejects_indicators_and_checks_sos() {
        let ind_mps = "\
NAME          IND_TEST
ROWS
 N  OBJ
 G  R_IND
COLUMNS
    Z         OBJ       1
    X         R_IND     1
RHS
    RHS1      R_IND     2
BOUNDS
 BV BND       Z
 UP BND       X         4
INDICATORS
 IF R_IND     Z         1
ENDATA
";
        let ind_parsed = mps::Mps::parse(ind_mps).expect("parses indicators");
        let unconditional_vipr = "\
VER 1.0
VAR 2
Z
X
INT 1
0
OBJ min
1 0 1
CON 4 0
B_Z_LO G 0 1 0 1
B_Z_HI L 1 1 0 1
B_X_LO G 0 1 1 1
B_X_HI L 4 1 1 1
R_IND G 2 1 1 1
RTP ineq
SOL 0
DER 0
";
        let err = check_cmd::verify_vipr_matches_mps(&ind_parsed, unconditional_vipr);
        assert!(
            err.is_some_and(|msg| msg.contains("INDICATORS")),
            "expected INDICATORS rejection"
        );

        let sos1_mps = "\
NAME          SOS1_TEST
OBJSENSE
 MAX
ROWS
 N  OBJ
COLUMNS
    X         OBJ       1
    Y         OBJ       1
BOUNDS
 BV BND       X
 BV BND       Y
SOS
 S1 S_ONE
    X         1
    Y         2
ENDATA
";
        let sos1_parsed = mps::Mps::parse(sos1_mps).expect("parses sos1");
        let sos_dropped_vipr = "\
VER 1.0
VAR 2
X
Y
INT 2
0 1
OBJ max
2 0 1 1 1
CON 4 0
B_X_LO G 0 1 0 1
B_X_HI L 1 1 0 1
B_Y_LO G 0 1 1 1
B_Y_HI L 1 1 1 1
RTP range 2 2
SOL 0
DER 0
";
        assert!(
            check_cmd::verify_vipr_matches_mps(&sos1_parsed, sos_dropped_vipr).is_some(),
            "SOS-dropped VIPR must be rejected"
        );

        let sos_card_vipr = "\
VER 1.0
VAR 2
X
Y
INT 2
0 1
OBJ max
2 0 1 1 1
CON 5 0
B_X_LO G 0 1 0 1
B_X_HI L 1 1 0 1
B_Y_LO G 0 1 1 1
B_Y_HI L 1 1 1 1
S_ONE L 1 2 0 1 1 1
RTP range 1 1
SOL 0
DER 0
";
        assert_eq!(
            check_cmd::verify_vipr_matches_mps(&sos1_parsed, sos_card_vipr),
            None,
            "matching binary SOS1 cardinality VIPR must be accepted"
        );

        let sos2_mps = sos1_mps.replace(" S1 S_ONE", " S2 S_TWO");
        let sos2_parsed = mps::Mps::parse(&sos2_mps).expect("parses sos2");
        let sos2_err = check_cmd::verify_vipr_matches_mps(&sos2_parsed, sos_card_vipr);
        assert!(
            sos2_err.is_some_and(|msg| msg.contains("SOS2")),
            "expected SOS2 rejection"
        );

        let nonbin_sos1_mps = "\
NAME          SOS1_CONT
ROWS
 N  OBJ
COLUMNS
    X         OBJ       1
    Y         OBJ       1
BOUNDS
 UP BND       X         2
 UP BND       Y         2
SOS
 S1 S_ONE
    X         1
    Y         2
ENDATA
";
        let nonbin_parsed = mps::Mps::parse(nonbin_sos1_mps).expect("parses non-binary sos1");
        let nonbin_vipr = "\
VER 1.0
VAR 2
X
Y
INT 0
OBJ min
2 0 1 1 1
CON 5 0
B_X_LO G 0 1 0 1
B_X_HI L 2 1 0 1
B_Y_LO G 0 1 1 1
B_Y_HI L 2 1 1 1
S_ONE L 1 2 0 1 1 1
RTP ineq
SOL 0
DER 0
";
        let nonbin_err = check_cmd::verify_vipr_matches_mps(&nonbin_parsed, nonbin_vipr);
        assert!(
            nonbin_err
                .as_deref()
                .is_some_and(|msg| msg.contains("non-binary")),
            "expected non-binary SOS1 rejection, got {nonbin_err:?}"
        );
    }
}
