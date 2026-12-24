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

/// Exchanges basics until no row of `B⁻¹` looks longer than [`LONGEST`].
pub(super) fn condition(
    frame: &mut frame::Frame<'_>,
    limits: &mut push::Limits<'_, '_>,
) -> Result<push::Flow, session::InvariantError> {
    let probe = probe(frame.scaling.rows())?;
    let mut solved = scattered::Scattered::new(frame.scaling.rows());
    let mut lengths: Vec<f64> = Vec::new();
    let max_exchanges = (frame.scaling.rows() as usize).saturating_mul(2).max(16);

    for _ in 0..max_exchanges {
        if limits.spent(frame) {
            return Ok(push::Flow::Stopped);
        }
        let fresh = frame.inverse.updates() == 0;
        if fresh || lengths.is_empty() {
            solved.clear();
            frame
                .inverse
                .ftran(&probe, &mut solved, route::Purpose::Sample)?;
            lengths.clear();
            lengths.extend_from_slice(solved.values());
        }
        frame.scanned += kernel::ops(lengths.len());
        let Some(at) = longest(&lengths) else {
            // Only a fresh factor's word counts.
            if fresh {
                return Ok(push::Flow::Done);
            }
            if frame.factor(limits.cancel)? == frame::Factored::Cancelled {
                return Ok(push::Flow::Stopped);
            }
            continue;
        };

        let position = slot::Position::from_slot(kernel::narrow(at, SITE)?);
        frame.workspace.btran_unit(&mut frame.inverse, position)?;
        frame.workspace.price_indexed(frame.scaling, &frame.state)?;
        let Some(entering) = widest(frame)? else {
            return Ok(push::Flow::Done);
        };
        frame
            .workspace
            .ftran_entering(&mut frame.inverse, frame.scaling, entering)?;
        let column = frame.workspace.column();
        let pivot = column.value(position).unwrap_or(0.0);
        if !pivot.is_finite() || pivot.abs() <= 1.0 {
            return Ok(push::Flow::Done);
        }
        let step = kernel::at(&lengths, at, SITE)? / pivot;
        if !step.is_finite() {
            return Ok(push::Flow::Done);
        }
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

// The first of the longest rows beyond the limit; one that is not finite is as long as any.
fn longest(lengths: &[f64]) -> Option<usize> {
    let mut worst = (LONGEST, None);
    for (at, length) in lengths.iter().enumerate() {
        let length = if length.is_finite() {
            length.abs()
        } else {
            f64::INFINITY
        };
        if length > worst.0 {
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
    use crate::barrier::basis_recovery::condition;

    #[test]
    fn the_longest_row_is_found_and_one_that_is_not_finite_beats_it() {
        let row = condition::LONGEST;

        assert_eq!(condition::longest(&[1.0, -row, 0.5 * row]), None);
        assert_eq!(condition::longest(&[2.0 * row, -3.0 * row]), Some(1));
        assert_eq!(condition::longest(&[3.0 * row, f64::NAN]), Some(1));
        assert_eq!(condition::longest(&[]), None);
    }
}
