use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _};

use milp_core::certificate;
use milp_search::certificate::manifest::lines;
use milp_search::certificate::problem::constraint;
use milp_search::certificate::searching::reason;
use milp_search::certificate::{self as outer_cert, problem as stated};

fn parse_rational(text: &str) -> BigRational {
    match text.split_once('/') {
        Some((numerator, denominator)) => BigRational::new(
            numerator.parse::<BigInt>().unwrap(),
            denominator.parse::<BigInt>().unwrap(),
        ),
        None => BigRational::from_integer(text.parse::<BigInt>().unwrap()),
    }
}

// Parses formatted VIPR derivation lines back into structured `Derivation` values for mutant tests.
pub fn parse_lines(lines: &lines::Lines) -> Vec<outer_cert::Derivation> {
    lines
        .iter()
        .map(|text| {
            let mut tokens = text.split_ascii_whitespace();
            let name = tokens.next().unwrap().to_owned();
            let sense = match tokens.next().unwrap() {
                "L" => outer_cert::Sense::AtMost,
                "G" => outer_cert::Sense::AtLeast,
                "E" => outer_cert::Sense::Equal,
                other => panic!("unexpected sense: {other}"),
            };
            let rhs = parse_rational(tokens.next().unwrap());
            let terms = match tokens.next().unwrap() {
                "OBJ" => None,
                count => {
                    let count: usize = count.parse().unwrap();
                    let mut listed = Vec::with_capacity(count);
                    for _ in 0..count {
                        let column: usize = tokens.next().unwrap().parse().unwrap();
                        let value = parse_rational(tokens.next().unwrap());
                        listed.push((column, value));
                    }
                    Some(listed)
                }
            };
            assert_eq!(tokens.next().unwrap(), "{");
            let reason = match tokens.next().unwrap() {
                "asm" => {
                    assert_eq!(tokens.next().unwrap(), "}");
                    reason::Reason::Asm
                }
                "uns" => {
                    let i1 = certificate::Line::new(tokens.next().unwrap().parse().unwrap());
                    let l1 = certificate::Line::new(tokens.next().unwrap().parse().unwrap());
                    let i2 = certificate::Line::new(tokens.next().unwrap().parse().unwrap());
                    let l2 = certificate::Line::new(tokens.next().unwrap().parse().unwrap());
                    assert_eq!(tokens.next().unwrap(), "}");
                    reason::Reason::Uns {
                        first: (i1, l1),
                        second: (i2, l2),
                    }
                }
                word @ ("lin" | "rnd") => {
                    let count: usize = tokens.next().unwrap().parse().unwrap();
                    let mut listed = Vec::with_capacity(count);
                    for _ in 0..count {
                        let index = certificate::Line::new(tokens.next().unwrap().parse().unwrap());
                        let multiplier = parse_rational(tokens.next().unwrap());
                        listed.push((index, multiplier));
                    }
                    assert_eq!(tokens.next().unwrap(), "}");
                    match word {
                        "lin" => reason::Reason::Lin(listed),
                        _ => reason::Reason::Rnd(listed),
                    }
                }
                other => panic!("unexpected reason: {other}"),
            };
            assert_eq!(tokens.next().unwrap(), "-1");
            assert!(tokens.next().is_none());

            outer_cert::Derivation::new(
                constraint::Constraint::new(name, sense, rhs, terms),
                reason,
            )
        })
        .collect()
}

// The objective's least value over the problem's own boxes, as the last line at `at`, so that a
// checker reads every line before it to reach the claim.
pub fn least(problem: &stated::Problem, at: u64) -> (outer_cert::Derivation, BigRational) {
    let mut listed = Vec::new();
    let mut value = BigRational::from_integer(0.into());
    for (column, cost) in problem.objective() {
        let (lower, upper) = problem.columns().get(*column).unwrap();
        let (line, bound) = match cost.is_positive() {
            true => lower.clone().unwrap(),
            false => upper.clone().unwrap(),
        };
        value += cost * bound;
        listed.push((line, cost.clone()));
    }
    let line = outer_cert::Derivation::new(
        constraint::Constraint::new(
            format!("D{at}"),
            outer_cert::Sense::AtLeast,
            value.clone(),
            None,
        ),
        reason::Reason::Lin(listed),
    );

    (line, value)
}

// The mutants of the replay's lines from `from` on: the premise's multiplier doubled and its
// sign flipped (on an upper-side and a lower-side premise), a step's right side tightened by one
// on an integer column or a half on a continuous one, a substitution's rounding moved onto the
// continuous column, and a line a later one reads dropped.
pub fn mutants(
    problem: &stated::Problem,
    derived: &[outer_cert::Derivation],
    from: usize,
) -> Vec<(&'static str, Vec<outer_cert::Derivation>)> {
    let first = problem.constraints().len() as u64;
    let sense_of = |at: certificate::Line| -> Option<outer_cert::Sense> {
        let index = usize::try_from(at.get()).ok()?;
        match index.checked_sub(problem.constraints().len()) {
            None => problem
                .constraints()
                .get(index)
                .map(constraint::Constraint::sense),
            Some(own) => derived.get(own).map(|line| line.constraint().sense()),
        }
    };
    let read: BTreeSet<u64> = derived
        .iter()
        .flat_map(|line| match line.reason() {
            reason::Reason::Lin(listed) | reason::Reason::Rnd(listed) => {
                listed.iter().map(|(at, _)| at.get()).collect::<Vec<_>>()
            }
            _ => Vec::new(),
        })
        .collect();
    let swapped = |at: usize, line: outer_cert::Derivation| {
        let mut mutant = derived.to_vec();
        if let Some(own) = mutant.get_mut(at) {
            *own = line;
        }
        mutant
    };
    let mut out = Vec::new();
    let mut premised: BTreeSet<&'static str> = BTreeSet::new();
    for (at, line) in derived.iter().enumerate().skip(from) {
        let stated = line.constraint();
        let terms = stated.terms().map(<[_]>::to_vec);
        let rebuilt = |rhs: BigRational, reason: reason::Reason| {
            outer_cert::Derivation::new(
                constraint::Constraint::new(
                    stated.name().to_owned(),
                    stated.sense(),
                    rhs,
                    terms.clone(),
                ),
                reason,
            )
        };
        let listed = match line.reason() {
            reason::Reason::Lin(listed) | reason::Reason::Rnd(listed) => listed.clone(),
            _ => continue,
        };
        let step = listed.len() > 1;
        if let Some((premise, _)) = listed.first().filter(|_| step) {
            let kind = match sense_of(*premise) {
                Some(outer_cert::Sense::AtLeast) => "lower",
                _ => "upper",
            };
            if premised.insert(kind) || at % 5 == 0 {
                for (mutation, factor) in [("doubled", 2), ("flipped", -1)] {
                    let changed: Vec<(certificate::Line, BigRational)> = listed
                        .iter()
                        .enumerate()
                        .map(|(place, (line, multiplier))| match place {
                            0 => (*line, multiplier * BigRational::from_integer(factor.into())),
                            _ => (*line, multiplier.clone()),
                        })
                        .collect();
                    let reason = match line.reason() {
                        reason::Reason::Rnd(_) => reason::Reason::Rnd(changed),
                        _ => reason::Reason::Lin(changed),
                    };
                    let kind = match (mutation, kind) {
                        ("doubled", "lower") => "doubled-lower",
                        ("doubled", _) => "doubled-upper",
                        (_, "lower") => "flipped-lower",
                        _ => "flipped-upper",
                    };
                    out.push((kind, swapped(at, rebuilt(stated.rhs().clone(), reason))));
                }
            }
        }
        if step || matches!(line.reason(), reason::Reason::Rnd(_)) {
            let integer = match stated.terms() {
                Some([(column, _)]) => problem.is_integer(*column),
                _ => true,
            };
            let unit = match integer {
                true => BigRational::one(),
                false => BigRational::new(1.into(), 2.into()),
            };
            let rhs = match stated.sense() {
                outer_cert::Sense::AtLeast => stated.rhs() + unit,
                _ => stated.rhs() - unit,
            };
            out.push((
                "tightened",
                swapped(at, rebuilt(rhs, line.reason().clone())),
            ));
        }
        // A substitution's rounding, its line after a joined line over the whole column.
        if let (reason::Reason::Rnd(rounded), Some(lifted)) = (line.reason(), at.checked_sub(2))
            && let [(joined, _)] = rounded.as_slice()
            && joined.get() + 1 == first + at as u64
            && let Some(reason::Reason::Lin(substituted)) =
                derived.get(at - 1).map(outer_cert::Derivation::reason)
            && substituted.first().map(|(own, _)| own.get()) == Some(first + lifted as u64)
            && let Some(lifted) = derived.get(lifted)
            && let Some([(column, coefficient)]) = lifted.constraint().terms()
            && !problem.is_integer(*column)
            && coefficient.is_positive()
        {
            let moved = outer_cert::Derivation::new(
                constraint::Constraint::new(
                    stated.name().to_owned(),
                    outer_cert::Sense::AtMost,
                    lifted.constraint().rhs().floor(),
                    Some(vec![(*column, BigRational::one())]),
                ),
                reason::Reason::Rnd(vec![(
                    certificate::Line::new(first + at as u64 - 2),
                    BigRational::one(),
                )]),
            );
            out.push(("moved-rnd", swapped(at, moved)));
        }
        if read.contains(&(first + at as u64)) && (step || at % 3 == 0) {
            let mut dropped = derived.to_vec();
            dropped.remove(at);
            out.push(("dropped", dropped));
        }
    }

    out
}
