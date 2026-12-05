//! Sequential Netlib + Kennington (109 instances) exact-LP verification gate.
//!
//! Run with:
//! `MILP_NETLIB_DIR=<dir> cargo test --profile ci -p milp-lp --test netlib_gate -- --ignored --nocapture`

use std::cmp::Reverse;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, Zero as _};

use milp_core::{check, clock, scale};
use milp_exact::{decimal, number};
use milp_format::mps as format_mps;
use milp_lp::{mps, solver};

const REQUIRED_KOCH_DIGITS: u32 = 30;

struct ManifestEntry {
    name: String,
    group: String,
    published_value: Option<String>,
}

struct InstanceTiming {
    name: String,
    group: String,
    elapsed_ms: u128,
    pivots: u64,
    digits: Option<u32>,
}

fn find_netlib_dir(workspace_root: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let mut candidates = Vec::new();
    if let Some(dir) = env::var_os("MILP_NETLIB_DIR") {
        candidates.push(PathBuf::from(dir));
    }
    if let Some(xdg) = env::var_os("XDG_CACHE_HOME") {
        candidates.push(PathBuf::from(xdg).join("milp").join("netlib"));
    }
    if let Some(home) = env::var_os("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".cache")
                .join("milp")
                .join("netlib"),
        );
    }
    candidates.push(workspace_root.join("benchmarks").join("netlib"));

    for dir in &candidates {
        if dir.is_dir() {
            return Ok(dir.clone());
        }
    }

    Err("Netlib directory not found; set MILP_NETLIB_DIR or populate XDG cache/milp/netlib".into())
}

fn resolve_mps_path(dir: &Path, name: &str) -> Option<PathBuf> {
    let exact = dir.join(format!("{name}.mps"));
    if exact.is_file() {
        return Some(exact);
    }
    let upper = dir.join(format!("{}.mps", name.to_ascii_uppercase()));
    if upper.is_file() {
        return Some(upper);
    }
    let upper_ext = dir.join(format!("{}.MPS", name.to_ascii_uppercase()));
    upper_ext.is_file().then_some(upper_ext)
}

fn load_manifest(path: &Path) -> Result<Vec<ManifestEntry>, Box<dyn std::error::Error>> {
    let text = fs::read_to_string(path)?;
    let mut entries = Vec::new();
    let mut saw_header = false;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !saw_header && trimmed.starts_with("name\t") {
            saw_header = true;
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        let [name, group, _url, _sha_f, _sha_m, val] = fields.as_slice() else {
            return Err(format!("malformed manifest row at line {}", idx + 1).into());
        };
        entries.push(ManifestEntry {
            name: (*name).to_owned(),
            group: (*group).to_owned(),
            published_value: (*val != "-").then(|| (*val).to_owned()),
        });
    }

    Ok(entries)
}

fn koch_compare(
    exact: &BigRational,
    printed: &str,
) -> Result<(bool, u32), Box<dyn std::error::Error>> {
    let parsed: decimal::Decimal = printed
        .parse()
        .map_err(|err| format!("failed to parse published decimal {printed:?}: {err}"))?;
    let printed_rat = number::Rational::from_decimal(&parsed).into_big_rational();

    let mantissa = printed.split(['e', 'E']).next().unwrap_or("");
    let significant = u32::try_from(
        mantissa
            .chars()
            .filter(char::is_ascii_digit)
            .skip_while(|&c| c == '0')
            .count(),
    )
    .unwrap_or(0);
    let digit_len = i64::try_from(parsed.mantissa().abs().to_string().len()).unwrap_or(0);
    let power = digit_len.saturating_add(i64::from(parsed.exponent()));

    let diff = (exact - &printed_rat).abs();
    let unit = |digit: u32| {
        let exp = power - i64::from(digit);
        let ten = BigInt::from(10).pow(u32::try_from(exp.unsigned_abs()).unwrap_or(0));
        if exp >= 0 {
            BigRational::from_integer(ten)
        } else {
            BigRational::new(BigInt::from(1), ten)
        }
    };
    let digits = (0..=40).rev().find(|&d| diff <= unit(d)).unwrap_or(0);
    let exact_match = if significant < REQUIRED_KOCH_DIGITS {
        diff.is_zero()
    } else {
        diff <= unit(REQUIRED_KOCH_DIGITS)
    };

    Ok((exact_match, digits))
}

#[test]
#[ignore]
fn netlib_109_exact_gate() -> Result<(), Box<dyn std::error::Error>> {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = crate_dir
        .parent()
        .and_then(Path::parent)
        .ok_or("failed to locate workspace root")?;
    let manifest_path = workspace_root
        .join("bench")
        .join("manifests")
        .join("netlib.tsv");
    let netlib_dir = find_netlib_dir(workspace_root)?;
    let entries = load_manifest(&manifest_path)?;

    let scaler =
        scale::ExactScaler::new(scale::ScalePolicy::Compat(scale::CompatPolicy::standard()));
    let options = solver::LpOptions::default();

    let total_start = Instant::now();
    let mut exact_count = 0_usize;
    let mut wrong_count = 0_usize;
    let mut timings = Vec::with_capacity(entries.len());

    for (idx, entry) in entries.iter().enumerate() {
        let Some(mps_path) = resolve_mps_path(&netlib_dir, &entry.name) else {
            return Err(format!(
                "missing MPS file for {} in {}",
                entry.name,
                netlib_dir.display()
            )
            .into());
        };
        let inst_start = Instant::now();
        let parsed = format_mps::Mps::read(&mps_path)?;
        let raw_model = mps::to_raw(&parsed)?;
        let scaled = scaler.scale(&raw_model, None)?;

        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let outcome = solver::LpSolver::solve_scaled(&scaled, &options, &mut clk, None)?;
        let elapsed_ms = inst_start.elapsed().as_millis();

        if outcome.verdict() != solver::LpVerdict::Optimal {
            wrong_count += 1;
            println!(
                "[{:>3}/{}] {:<12} ({:<10}) WRONG verdict={:?} pivots={} ms={}",
                idx + 1,
                entries.len(),
                entry.name,
                entry.group,
                outcome.verdict(),
                outcome.pivots(),
                elapsed_ms
            );
            continue;
        }

        let (Some(primals), Some(obj_reported)) = (outcome.primals_slice(), outcome.objective())
        else {
            wrong_count += 1;
            continue;
        };
        let checked_objs = check::check_raw(&raw_model, primals, check::CheckMode::Relaxed)?;
        let checked_obj = checked_objs
            .first()
            .ok_or_else(|| format!("{}: missing checked objective", entry.name))?;
        if checked_obj != obj_reported {
            wrong_count += 1;
            println!(
                "[{:>3}/{}] {:<12} ({:<10}) WRONG obj mismatch checked={checked_obj} vs outcome={obj_reported}",
                idx + 1,
                entries.len(),
                entry.name,
                entry.group,
            );
            continue;
        }

        let digits = match &entry.published_value {
            Some(published) => {
                let obj_const = raw_model
                    .objectives
                    .first()
                    .map_or_else(number::Rational::zero, |o| {
                        number::Rational::from_decimal(&o.constant)
                    });
                let exact_without_const = (checked_obj - &obj_const).to_big_rational();
                let (ok, agree_digits) = koch_compare(&exact_without_const, published)?;
                if !ok {
                    wrong_count += 1;
                    println!(
                        "[{:>3}/{}] {:<12} ({:<10}) WRONG Koch disagree digits={agree_digits} exact={checked_obj} published={published}",
                        idx + 1,
                        entries.len(),
                        entry.name,
                        entry.group,
                    );
                    continue;
                }
                Some(agree_digits)
            }
            None => None,
        };

        exact_count += 1;
        println!(
            "[{:>3}/{}] {:<12} ({:<10}) EXACT pivots={:<7} digits={:<4} work={:<9} ms={}",
            idx + 1,
            entries.len(),
            entry.name,
            entry.group,
            outcome.pivots(),
            digits.map_or_else(|| "-".to_owned(), |d| d.to_string()),
            clk.spent_raw(),
            elapsed_ms
        );
        timings.push(InstanceTiming {
            name: entry.name.clone(),
            group: entry.group.clone(),
            elapsed_ms,
            pivots: outcome.pivots(),
            digits,
        });
    }

    timings.sort_by_key(|t| Reverse(t.elapsed_ms));
    println!(
        "\nNetlib+Kennington summary: total={} exact={} wrong={} elapsed_s={:.2}",
        entries.len(),
        exact_count,
        wrong_count,
        total_start.elapsed().as_secs_f64()
    );
    println!("Slowest 10 instances:");
    for t in timings.iter().take(10) {
        println!(
            "  {:<12} ({:<10}) {:>8} ms  pivots={:<7} digits={}",
            t.name,
            t.group,
            t.elapsed_ms,
            t.pivots,
            t.digits.map_or_else(|| "-".to_owned(), |d| d.to_string())
        );
    }

    assert_eq!(
        entries.len(),
        109,
        "expected 109 Netlib+Kennington instances"
    );
    assert_eq!(wrong_count, 0, "unexpected wrong Netlib instances");
    assert_eq!(
        exact_count,
        entries.len(),
        "expected 109/109 exact Netlib solves"
    );

    Ok(())
}
