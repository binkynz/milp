//! Repair of a first basis that is nonsingular only on paper.
//!
//! A random right-hand side meets every row of `B⁻¹` with about that row's length, so
//! one solve finds the basics that lie almost in the span of the others. Each is exchanged for
//! the nonbasic with the largest entry in its tableau row, which multiplies `|det B|` by that
//! entry.

use milp_core::index::Key as _;

use super::{frame, push};
use crate::barrier::kernel;
use crate::factor::route;
use crate::sparse::scattered;
use crate::state::partition;
use crate::{session, slot};

const SITE: &&str = &"basis_recovery::condition";

// Longest acceptable row of `B⁻¹`: about the square root of the largest growth that still leaves a
// correct digit.
const LONGEST: f64 = 1e8;

// Most rows to pass over between two exchanges. Each takes the solves of a pivot.
const PASSES: usize = 8;

/// Exchanges basics until no row of `B⁻¹` looks longer than [`LONGEST`]. A row that no exchange
/// shortens is passed over for the next longest.
pub(super) fn condition(
    frame: &mut frame::Frame<'_>,
    limits: &mut push::Limits<'_, '_>,
) -> Result<push::Flow, session::InvariantError> {
    let probe = probe(frame.scaling.rows())?;
    let mut solved = scattered::Scattered::new(frame.scaling.rows());
    let mut lengths: Vec<f64> = Vec::new();
    // Rows no exchange shortens in the basis as it is.
    let mut passed: Vec<usize> = Vec::new();
    let max_exchanges = (frame.scaling.rows() as usize).saturating_mul(2).max(16);

    for _ in 0..max_exchanges {
        if limits.spent(frame) {
            return Ok(push::Flow::Stopped);
        }
        let fresh = frame.inverse.updates() == 0;
        if (fresh && passed.is_empty()) || lengths.is_empty() {
            solved.clear();
            frame
                .inverse
                .ftran(&probe, &mut solved, route::Purpose::Sample)?;
            lengths.clear();
            lengths.extend_from_slice(solved.values());
        }
        frame.scanned += kernel::ops(lengths.len());
        let Some(at) = longest(&lengths, &passed) else {
            // Only a fresh factor's word counts unless rows were already passed over.
            if fresh || !passed.is_empty() {
                return Ok(push::Flow::Done);
            }
            if frame.factor(limits.cancel)? == frame::Factored::Cancelled {
                return Ok(push::Flow::Stopped);
            }
            continue;
        };

        let position = slot::Position::from_slot(kernel::narrow(at, SITE)?);
        let length = kernel::at(&lengths, at, SITE)?;
        if !length.is_finite() && !fresh {
            // Only an updated factor's non-finite length earns a refactor and re-measure.
            if frame.factor(limits.cancel)? == frame::Factored::Cancelled {
                return Ok(push::Flow::Stopped);
            }
            passed.clear();
            lengths.clear();
            continue;
        }
        let Some((entering, step)) = exchange(frame, position, length)? else {
            passed.push(at);
            if passed.len() >= PASSES {
                return Ok(push::Flow::Done);
            }
            continue;
        };
        passed.clear();
        let column = frame.workspace.column();
        let mut poisoned = false;
        for (other, alpha) in column.entries() {
            let delta = step * alpha;
            let slot = kernel::at_mut(&mut lengths, other.slot(), SITE)?;
            if !delta.is_finite() || !(*slot - delta).is_finite() {
                poisoned = true;
                break;
            }
            *slot -= delta;
        }
        if poisoned {
            lengths.clear();
        } else {
            *kernel::at_mut(&mut lengths, at, SITE)? = step;
        }
        limits.stats.conditioning_exchanges = limits.stats.conditioning_exchanges.saturating_add(1);
        if frame.evict(position, entering, limits.cancel)? == frame::Factored::Cancelled {
            return Ok(push::Flow::Stopped);
        }
    }
    Ok(push::Flow::Done)
}

// What to exchange the basic at `position` for, whose row is `length` long, and the length of the
// row afterwards. Leaves the entering column solved. `None` if that would not shorten the row.
fn exchange(
    frame: &mut frame::Frame<'_>,
    position: slot::Position,
    length: f64,
) -> Result<Option<(slot::Var, f64)>, session::InvariantError> {
    if !length.is_finite() {
        return Ok(None);
    }
    frame.workspace.btran_unit(&mut frame.inverse, position)?;
    frame.workspace.price_indexed(frame.scaling, &frame.state)?;
    let Some(entering) = widest(frame)? else {
        return Ok(None);
    };
    frame
        .workspace
        .ftran_entering(&mut frame.inverse, frame.scaling, entering)?;
    let pivot = frame.workspace.column().value(position).unwrap_or(0.0);
    let step = length / pivot;

    Ok((pivot.is_finite() && pivot.abs() > 1.0 && step.is_finite()).then_some((entering, step)))
}

// Random signs with sizes from a half to one, so that no two entries cancel exactly.
fn probe(rows: u32) -> Result<scattered::Scattered<slot::Row>, session::InvariantError> {
    let mut probe = scattered::Scattered::new(rows);
    for slot in 0..rows {
        let [sign, size, ..] = partition::SplitMix::mix(u64::from(slot)).to_le_bytes();
        let size = 0.5 + f64::from(size) / 512.0;
        let value = if sign & 1 == 1 { -size } else { size };
        probe.add(slot::Row::from_slot(slot), value, scattered::Mode::Dense)?;
    }
    Ok(probe)
}

// The first of the longest rows beyond the limit that is not in `passed`; one that is not finite
// is as long as any.
fn longest(lengths: &[f64], passed: &[usize]) -> Option<usize> {
    let mut worst = (LONGEST, None);
    for (at, length) in lengths.iter().enumerate() {
        let length = if length.is_finite() {
            length.abs()
        } else {
            f64::INFINITY
        };
        if length > worst.0 && !passed.contains(&at) {
            worst = (length, Some(at));
        }
    }
    worst.1
}

// The nonbasic with the largest entry in the priced row, if that is more than one.
fn widest(frame: &mut frame::Frame<'_>) -> Result<Option<slot::Var>, session::InvariantError> {
    let mut best = (1.0, None);
    for (var, alpha) in frame.workspace.row().entries() {
        frame.scanned += 1;
        if alpha.is_finite() && alpha.abs() > best.0 && !frame.state.partition().is_basic(var)? {
            best = (alpha.abs(), Some(var));
        }
    }
    Ok(best.1)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::index::Key as _;

    use crate::barrier::basis_recovery::{self, classify, condition, frame, push};
    use crate::barrier::{fixture, problem};
    use crate::factor::route;
    use crate::sparse::scattered;
    use crate::{policy, session, slot};

    #[test]
    fn the_longest_row_is_found_and_one_that_is_not_finite_beats_it() {
        let row = condition::LONGEST;

        assert_eq!(condition::longest(&[1.0, -row, 0.5 * row], &[]), None);
        assert_eq!(condition::longest(&[2.0 * row, -3.0 * row], &[]), Some(1));
        assert_eq!(condition::longest(&[3.0 * row, f64::NAN], &[]), Some(1));
        assert_eq!(condition::longest(&[], &[]), None);
    }

    #[test]
    fn a_row_passed_over_leaves_the_next_longest() {
        let row = condition::LONGEST;
        let lengths = [2.0 * row, f64::NAN, -3.0 * row, 1.0];

        assert_eq!(condition::longest(&lengths, &[1]), Some(2));
        assert_eq!(condition::longest(&lengths, &[1, 2]), Some(0));
        assert_eq!(condition::longest(&lengths, &[1, 2, 0]), None);
    }

    // Two pairs of nearly parallel columns, the first the nearer to parallel. The factor holds
    // both, while the state calls the logicals of the first pair's rows basic. That leaves only
    // the pair itself to enter there, with entries of exactly one.
    #[test]
    fn the_next_longest_row_is_repaired_when_the_longest_is_stuck() {
        let (near, far) = (1_i64 << 32, 1_i64 << 29);
        let equal = (Some(0), Some(0));
        let program = fixture::program(
            &[(Some(-1), Some(1)); 4],
            &[
                (vec![(0, near), (1, near)], equal),
                (vec![(0, near), (1, near + 1)], equal),
                (vec![(2, far), (3, far)], equal),
                (vec![(2, far), (3, far + 1)], equal),
            ],
            &[1; 4],
            0,
        );
        let session = session::Session::new(
            Arc::new(program.model.clone()),
            policy::SimplexPolicy::default(),
        );
        let pair = classify::Pair {
            value: vec![0.0; 8],
            point: vec![0.0; 8],
            reduced: vec![0.0; 8],
            ratio: vec![0.0; 8],
            rest: vec![classify::Rest::Lower; 8],
            sides: vec![problem::Interval::of(Some(-1), Some(1)); 8],
        };
        let columns = [0, 1, 2, 3].map(|slot| Some(slot::Var::from_slot(slot)));
        let [_, _, third, fourth] = columns;
        let mut frame = frame::Frame::new(&session, pair.clone(), &columns).unwrap();
        frame.factor(None).unwrap();
        assert_eq!(frame.factorizations, 1);
        frame.state = frame::Frame::new(&session, pair, &[None, None, third, fourth])
            .unwrap()
            .state;

        let mut clock = fixture::clock();
        let mut stats = basis_recovery::RecoveryStats::default();
        let mut limits = push::Limits {
            cancel: None,
            clock: &mut clock,
            tolerance: session.policy().numerical.feasibility,
            stats: &mut stats,
        };
        // The rows go down in length from the stuck pair to the other one.
        let mut solved = scattered::Scattered::new(4);
        frame
            .inverse
            .ftran(
                &condition::probe(4).unwrap(),
                &mut solved,
                route::Purpose::Sample,
            )
            .unwrap();
        let mut passed = Vec::new();
        while let Some(at) = condition::longest(solved.values(), &passed) {
            passed.push(at);
        }
        assert_eq!(passed.len(), 4, "{:?}", solved.values());
        assert!(passed.iter().take(2).all(|&at| at < 2), "{passed:?}");
        for slot in 0..2 {
            let position = slot::Position::from_slot(slot);
            assert_eq!(condition::exchange(&mut frame, position, 1e9), Ok(None));
        }
        assert_eq!(
            condition::condition(&mut frame, &mut limits),
            Ok(push::Flow::Done)
        );
        assert!(stats.conditioning_exchanges > 0, "{stats:?}");
    }
}
