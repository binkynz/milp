//! Dual and primal pushes that turn a complementary pair with superbasics into a vertex.
//!
//! A dual push drives the reduced cost of a basic resting on a bound to zero along its tableau
//! row; the first nonbasic whose own reduced cost would turn wrong-signed takes its place. A
//! superbasic has none to give and blocks at once, so it enters wherever it can. A primal push
//! then moves each superbasic left to a bound along its tableau column, or into the basis for the
//! first basic that meets a bound. Where only pivots too small to take stop it either way, it goes
//! on past them to one that will do. Each push settles one variable for good, so both passes are
//! finite.
//!
//! A pair that is not quite complementary may put variables at bounds that the basics cannot make
//! up for. Those then start the primal pushes from where the pair has them.
//!
//! # References
//!
//! - Nimrod Megiddo (1991). On finding primal- and dual-optimal bases. ORSA Journal on Computing 3(1):63-65.
//! - Robert E. Bixby, Matthew J. Saltzman (1994). Recovering an optimal LP basis from an interior point solution. Operations Research Letters 15(4):169-178.
//! - Paula M. J. Harris (1973). Pivot selection methods of the Devex LP code. Mathematical Programming 5(1):1-28.

use milp_core::clock;
use milp_core::index::Key as _;

use super::{classify, frame};
use crate::barrier::kernel;
use crate::policy::numerical;
use crate::state::partition;
use crate::{session, slot};

const SITE: &&str = &"basis_recovery::push";

// Share of a feasibility tolerance the ratio tests give away for a larger pivot.
const SLACK: f64 = 0.1;

// Feasibility tolerances a basic may be left outside its bounds by so that a superbasic does not
// stay between its own. Left there, the vertex would have it at a bound, however far off, and with
// it every basic its column meets.
const LOOSE: f64 = 3e6;

// The least pivot worth that much, over the largest entry of its column.
const SOLID: f64 = 1e-3;

/// Whether a pass went through or the clock or the caller stopped it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Flow {
    Done,
    Stopped,
}

/// Limits both passes poll between pushes.
pub(super) struct Limits<'c, 'a> {
    pub(super) cancel: Option<&'c clock::CancelToken>,
    pub(super) clock: &'c mut clock::DetClock,
    pub(super) tolerance: numerical::Feasibility,
    pub(super) stats: &'a mut super::RecoveryStats,
}

impl Limits<'_, '_> {
    /// Charges the frame's work and reports whether to stop.
    pub(super) fn spent(&mut self, frame: &mut frame::Frame<'_>) -> bool {
        frame.charge(self.clock);
        self.clock.is_frame_expired() || clock::CancelToken::any_cancelled(self.cancel)
    }
}

// The first variable to meet its limit along a push, preferring a large pivot among near ties.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Block<K> {
    key: K,
    pivot: f64,
    step: f64,
}

// Two-pass ratio test: relax every limit by `slack`, then take the largest pivot whose own limit
// lies within the relaxed step. The relaxed step only shrinks, so a limit beyond it is dropped as
// it is offered.
#[derive(Debug)]
struct Blocks<K> {
    found: Vec<Block<K>>,
    slack: f64,
    reach: f64,
    relaxed: f64,
}

impl<K: Copy> Blocks<K> {
    fn new() -> Blocks<K> {
        Blocks {
            found: Vec::new(),
            slack: 0.0,
            reach: 0.0,
            relaxed: 0.0,
        }
    }

    // Starts over for a push that ends after `reach`, with limits relaxed by `slack`.
    fn start(&mut self, slack: f64, reach: f64) {
        self.found.clear();
        self.slack = slack;
        self.reach = reach;
        self.relaxed = reach;
    }

    fn offer(&mut self, key: K, pivot: f64, room: f64) {
        let step = room / pivot.abs();
        if step <= self.relaxed {
            self.relaxed = self.relaxed.min((room + self.slack) / pivot.abs());
            self.found.push(Block { key, pivot, step });
        }
    }

    // `None` if the push ends before anything blocks it.
    fn first(&self) -> Option<Block<K>> {
        if self.relaxed >= self.reach {
            return None;
        }
        let mut best: Option<Block<K>> = None;
        for &block in &self.found {
            if block.step <= self.relaxed
                && best.is_none_or(|best| block.pivot.abs() > best.pivot.abs())
            {
                best = Some(block);
            }
        }
        best
    }
}

/// Pushes every nonzero reduced cost out of the basis.
pub(super) fn dual(
    frame: &mut frame::Frame<'_>,
    limits: &mut Limits<'_, '_>,
) -> Result<Flow, session::InvariantError> {
    let mut queue = Vec::new();
    for &var in frame.state.partition().basic_slice() {
        if kernel::at(&frame.pair.reduced, var.slot(), SITE)? != 0.0 {
            queue.push((kernel::at(&frame.pair.ratio, var.slot(), SITE)?, var));
        }
    }
    queue.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.slot().cmp(&b.1.slot())));

    let mut blocks = Blocks::new();
    for (_, var) in queue {
        if limits.spent(frame) {
            return Ok(Flow::Stopped);
        }
        if push_dual(frame, limits, &mut blocks, var)? == frame::Factored::Cancelled {
            return Ok(Flow::Stopped);
        }
    }
    Ok(Flow::Done)
}

fn push_dual(
    frame: &mut frame::Frame<'_>,
    limits: &mut Limits<'_, '_>,
    blocks: &mut Blocks<slot::Var>,
    var: slot::Var,
) -> Result<frame::Factored, session::InvariantError> {
    loop {
        let partition::Status::Basic(position) = frame.state.partition().status(var)? else {
            return Ok(frame::Factored::Yes);
        };
        let reduced = kernel::at(&frame.pair.reduced, var.slot(), SITE)?;
        if reduced.abs() <= limits.tolerance.dual {
            return settle_basic(frame, var);
        }

        frame.workspace.btran_unit(&mut frame.inverse, position)?;
        frame.workspace.price_indexed(frame.scaling, &frame.state)?;
        blocks.start(SLACK * limits.tolerance.dual, reduced.abs());
        let least = frame.inverse.pivot_tolerance();
        for (other, alpha) in frame.workspace.row().entries() {
            frame.scanned += 1;
            if alpha.abs() < least || frame.state.partition().is_basic(other)? {
                continue;
            }
            let sides = kernel::at(&frame.pair.sides, other.slot(), SITE)?;
            let falls = alpha * reduced > 0.0;
            let stops = match kernel::at(&frame.pair.rest, other.slot(), SITE)? {
                _ if sides.fixed() => false,
                classify::Rest::Lower => falls,
                classify::Rest::Upper => !falls,
                classify::Rest::Interior => true,
            };
            if stops {
                let room = kernel::at(&frame.pair.reduced, other.slot(), SITE)?.abs();
                blocks.offer(other, alpha, room);
            }
        }

        let Some(block) = blocks.first() else {
            limits.stats.dual_pushes += 1;
            step_dual(frame, reduced)?;
            return settle_basic(frame, var);
        };

        frame
            .workspace
            .ftran_entering(&mut frame.inverse, frame.scaling, block.key)?;
        let solved = frame.workspace.column().value(position).unwrap_or(0.0);
        if frame.inverse.agreement(block.pivot, solved) == numerical::Agreement::Reject {
            if frame.inverse.updates() == 0 {
                return settle_basic(frame, var);
            }
            if frame.factor(limits.cancel)? == frame::Factored::Cancelled {
                return Ok(frame::Factored::Cancelled);
            }
            continue;
        }

        limits.stats.dual_pushes += 1;
        limits.stats.dual_exchanges += 1;
        let step = block.step * reduced.signum();
        step_dual(frame, step)?;
        let rest = kernel::at(&frame.pair.rest, var.slot(), SITE)?;
        *kernel::at_mut(&mut frame.pair.reduced, var.slot(), SITE)? = reduced - step;
        *kernel::at_mut(&mut frame.pair.reduced, block.key.slot(), SITE)? = 0.0;
        return frame.exchange(position, block.key, rest, limits.cancel);
    }
}

// z_N −= step · α_r, less what would leave a variable wrong-signed.
fn step_dual(frame: &mut frame::Frame<'_>, step: f64) -> Result<(), session::InvariantError> {
    if step == 0.0 {
        return Ok(());
    }
    for (other, alpha) in frame.workspace.row().entries() {
        frame.scanned += 1;
        let rest = kernel::at(&frame.pair.rest, other.slot(), SITE)?;
        let sides = kernel::at(&frame.pair.sides, other.slot(), SITE)?;
        let reduced = kernel::at_mut(&mut frame.pair.reduced, other.slot(), SITE)?;
        if !frame.state.partition().is_basic(other)? {
            *reduced = rest.clip(sides, *reduced - step * alpha);
        }
    }
    Ok(())
}

// A basic without a reduced cost: from here on it may lie anywhere between its bounds.
fn settle_basic(
    frame: &mut frame::Frame<'_>,
    var: slot::Var,
) -> Result<frame::Factored, session::InvariantError> {
    *kernel::at_mut(&mut frame.pair.reduced, var.slot(), SITE)? = 0.0;
    *kernel::at_mut(&mut frame.pair.rest, var.slot(), SITE)? = classify::Rest::Interior;
    Ok(frame::Factored::Yes)
}

/// Pushes every superbasic to a bound or into the basis, the ones nearest a bound first.
pub(super) fn primal(
    frame: &mut frame::Frame<'_>,
    limits: &mut Limits<'_, '_>,
) -> Result<Flow, session::InvariantError> {
    if thrown(frame, limits.tolerance.primal)? {
        put_back(frame, limits.tolerance.primal)?;
    }
    let mut queue = Vec::new();
    for (var, status) in frame.state.partition().statuses() {
        if !matches!(status, partition::Status::Basic(_))
            && kernel::at(&frame.pair.rest, var.slot(), SITE)? == classify::Rest::Interior
        {
            let value = frame.state.primal().value(var)?;
            let sides = kernel::at(&frame.pair.sides, var.slot(), SITE)?;
            queue.push(((value - sides.lower).min(sides.upper - value), var));
        }
    }
    queue.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.slot().cmp(&b.1.slot())));

    let mut blocks = Blocks::new();
    for (_, var) in queue {
        if limits.spent(frame) {
            return Ok(Flow::Stopped);
        }
        if push_primal(frame, limits, &mut blocks, var)? == frame::Factored::Cancelled {
            return Ok(Flow::Stopped);
        }
    }
    Ok(Flow::Done)
}

// Whether the basics together lie further outside their bounds than one may be left.
fn thrown(frame: &mut frame::Frame<'_>, tolerance: f64) -> Result<bool, session::InvariantError> {
    let mut excess = 0.0;
    for &var in frame.state.partition().basic_slice() {
        let sides = kernel::at(&frame.pair.sides, var.slot(), SITE)?;
        excess += sides.excess(frame.state.primal().value(var)?);
    }
    frame.scanned += u64::from(frame.scaling.rows());
    Ok(excess > LOOSE * tolerance)
}

// Makes superbasics of the nonbasics that lie elsewhere than in the point. It meets every row with
// the basics between their bounds, which a short way to a bound along a long column undoes.
fn put_back(frame: &mut frame::Frame<'_>, tolerance: f64) -> Result<(), session::InvariantError> {
    let mut moved = Vec::new();
    for (var, status) in frame.state.partition().statuses() {
        let point = kernel::at(&frame.pair.point, var.slot(), SITE)?;
        let by = point - frame.state.primal().value(var)?;
        if !matches!(status, partition::Status::Basic(_))
            && by.abs() > tolerance
            && !kernel::at(&frame.pair.sides, var.slot(), SITE)?.fixed()
        {
            moved.push((var, point));
        }
    }
    frame.scanned += kernel::ops(frame.pair.point.len());
    if moved.is_empty() {
        return Ok(());
    }
    for (var, point) in moved {
        frame.state.primal_mut().set(var, point)?;
        *kernel::at_mut(&mut frame.pair.rest, var.slot(), SITE)? = classify::Rest::Interior;
    }
    frame.settle()
}

fn push_primal(
    frame: &mut frame::Frame<'_>,
    limits: &mut Limits<'_, '_>,
    blocks: &mut Blocks<(slot::Position, classify::Rest)>,
    var: slot::Var,
) -> Result<frame::Factored, session::InvariantError> {
    if frame.state.partition().is_basic(var)? {
        return Ok(frame::Factored::Yes);
    }
    frame
        .workspace
        .ftran_entering(&mut frame.inverse, frame.scaling, var)?;
    limits.stats.primal_pushes += 1;

    let tolerance = limits.tolerance.primal;
    let least = frame.inverse.pivot_tolerance();
    if let Some(placed) = place(frame, limits, blocks, var, (SLACK * tolerance, least))? {
        return Ok(placed);
    }
    // The rounding of such a value alone passes the tolerance: no step from it can be trusted.
    let rounding = frame.state.primal().value(var)?.abs() * f64::EPSILON;
    if !rounding.is_finite() || rounding > tolerance {
        return Ok(frame::Factored::Yes);
    }
    let column = frame.workspace.column();
    let largest = column
        .entries()
        .filter(|(_, alpha)| alpha.is_finite())
        .fold(0.0_f64, |most, (_, alpha)| most.max(alpha.abs()));
    frame.scanned += kernel::ops(column.count());
    let least = least.max(SOLID * largest);
    let placed = place(frame, limits, blocks, var, (LOOSE * tolerance, least))?;
    Ok(placed.unwrap_or(frame::Factored::Yes))
}

// Moves the solved column's variable to its nearer bound or into the basis, or else the other way.
// Limits are relaxed by `slack`; `None` if a pivot under `least` stops it on both.
fn place(
    frame: &mut frame::Frame<'_>,
    limits: &mut Limits<'_, '_>,
    blocks: &mut Blocks<(slot::Position, classify::Rest)>,
    var: slot::Var,
    (slack, least): (f64, f64),
) -> Result<Option<frame::Factored>, session::InvariantError> {
    let value = frame.state.primal().value(var)?;
    let sides = kernel::at(&frame.pair.sides, var.slot(), SITE)?;
    let falls = value - sides.lower <= sides.upper - value;
    for falls in [falls, !falls] {
        let (rest, reach) = if falls {
            (classify::Rest::Lower, value - sides.lower)
        } else {
            (classify::Rest::Upper, sides.upper - value)
        };
        blocks.start(slack, reach);
        meeting(frame, falls, blocks, limits.tolerance.primal)?;
        if let Some(block) = blocks.first() {
            if block.pivot.abs() < least {
                continue;
            }
            let (position, leaving) = block.key;
            limits.stats.primal_exchanges += 1;
            return frame
                .exchange(position, var, leaving, limits.cancel)
                .map(Some);
        }
        if let (true, Some(side)) = (reach.is_finite(), rest.side()) {
            frame
                .state
                .placement()
                .flip_primal(var, frame.workspace.column(), side)?;
            frame.scanned += kernel::ops(frame.workspace.column().count());
            *kernel::at_mut(&mut frame.pair.rest, var.slot(), SITE)? = rest;
            return Ok(Some(frame::Factored::Yes));
        }
    }
    Ok(None)
}

// Offers the basics that may meet a bound before the solved column's variable has gone its reach
// down or up: position and bound, the tableau entry, and the distance left. A basic already
// outside is the simplex method's to repair; stopping for it would throw the others about.
fn meeting(
    frame: &mut frame::Frame<'_>,
    falls: bool,
    blocks: &mut Blocks<(slot::Position, classify::Rest)>,
    tolerance: f64,
) -> Result<(), session::InvariantError> {
    let reach = blocks.reach;
    for (position, alpha) in frame.workspace.column().entries() {
        frame.scanned += 1;
        if !alpha.is_finite() || alpha == 0.0 {
            continue;
        }
        if reach.is_finite() && alpha.abs() * reach <= SLACK * tolerance {
            continue;
        }
        let basic = frame.state.partition().basic_at(position)?;
        let value = frame.state.primal().value(basic)?;
        let sides = kernel::at(&frame.pair.sides, basic.slot(), SITE)?;
        let (rest, room) = if (alpha > 0.0) == falls {
            (classify::Rest::Upper, sides.upper - value)
        } else {
            (classify::Rest::Lower, value - sides.lower)
        };
        if room.is_finite() && room >= -tolerance {
            blocks.offer((position, rest), alpha, room.max(0.0));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::index::Key as _;

    use crate::barrier::basis_recovery::{self, classify, frame, push};
    use crate::barrier::{self, fixture, kernel, problem};
    use crate::policy::numerical;
    use crate::state::partition;
    use crate::{policy, session, slot};

    // Every point of `x0 + x1 = 4` in the box is optimal, and the basis starts from the logical.
    #[test]
    fn a_superbasic_enters_before_any_reduced_cost_moves() {
        let program = fixture::program(
            &[(Some(0), Some(10)), (Some(0), Some(10))],
            &[(vec![(0, 1), (1, 1)], (Some(4), None))],
            &[1, 1],
            4,
        );
        let point = barrier::Point {
            primal: vec![2.0, 2.0],
            dual: vec![1.0],
            reduced_costs: vec![0.0, 0.0],
            trend: vec![5.0, 5.0, -5.0],
            residuals: barrier::Residuals {
                primal: 0.0,
                dual: 0.0,
                gap: 0.0,
                primal_objective: 4.0,
                dual_objective: 4.0,
            },
        };
        let session = session::Session::new(
            Arc::new(program.model.clone()),
            policy::SimplexPolicy::default(),
        );
        let problem = problem::Problem::read(&program.model, program.objective).unwrap();
        let pair = classify::Pair::read(&session, &problem, &point).unwrap();
        let mut frame = frame::Frame::new(&session, pair, &[None]).unwrap();
        let mut stats = basis_recovery::RecoveryStats::default();
        let mut clock = fixture::clock();
        assert_eq!(frame.factor(None).unwrap(), frame::Factored::Yes);
        assert_eq!(frame.superbasic().unwrap(), 2);
        let mut limits = push::Limits {
            cancel: None,
            clock: &mut clock,
            tolerance: session.policy().numerical.feasibility,
            stats: &mut stats,
        };

        let done = push::dual(&mut frame, &mut limits).unwrap();

        assert_eq!(done, push::Flow::Done);
        assert_eq!(
            frame.state.partition().status(slot::Var::from_slot(2)),
            Ok(partition::Status::Lower)
        );
        assert_eq!(frame.superbasic().unwrap(), 1);
        assert_eq!((stats.dual_pushes, stats.dual_exchanges), (1, 1));
    }

    // Pushes a superbasic at `value` that two basics on their bounds stop at once, one each way,
    // with entries of 2^-31, while falling by four meets a third with an entry of one. Returns its
    // status and the sum of the basics' excesses.
    fn stranded(value: f64) -> (partition::Status, f64) {
        const FLAT: i64 = 1 << 31;
        const REST: i64 = 1 << 19;
        const END: i64 = 1 << 18;
        let equal = |side: i64| (Some(side), Some(side));
        let program = fixture::program(
            &[(Some(0), None); 4],
            &[
                (vec![(0, -1), (1, FLAT)], equal(-REST)),
                (vec![(0, 1), (2, FLAT)], equal(REST)),
                (vec![(0, -1), (3, 1)], equal(-END)),
            ],
            &[0; 4],
            0,
        );
        let point = barrier::Point {
            primal: vec![REST as f64, 0.0, 0.0, (REST - END) as f64],
            dual: vec![0.0; 3],
            reduced_costs: vec![0.0; 4],
            trend: vec![5.0; 7],
            residuals: barrier::Residuals {
                primal: 0.0,
                dual: 0.0,
                gap: 0.0,
                primal_objective: 0.0,
                dual_objective: 0.0,
            },
        };
        let session = session::Session::new(
            Arc::new(program.model.clone()),
            policy::SimplexPolicy::default(),
        );
        let problem = problem::Problem::read(&program.model, program.objective).unwrap();
        let pair = classify::Pair::read(&session, &problem, &point).unwrap();
        let owners = [1, 2, 3].map(|slot| Some(slot::Var::from_slot(slot)));
        let mut frame = frame::Frame::new(&session, pair, &owners).unwrap();
        assert_eq!(frame.factor(None).unwrap(), frame::Factored::Yes);
        frame.settle().unwrap();
        let var = slot::Var::from_slot(0);
        assert_eq!(frame.state.primal().value(var), Ok(8.0));
        frame.state.primal_mut().set(var, value).unwrap();
        let mut stats = basis_recovery::RecoveryStats::default();
        let mut clock = fixture::clock();
        let mut limits = push::Limits {
            cancel: None,
            clock: &mut clock,
            tolerance: numerical::Feasibility {
                primal: 1e-9,
                ..session.policy().numerical.feasibility
            },
            stats: &mut stats,
        };

        let done = push::primal(&mut frame, &mut limits).unwrap();

        assert_eq!(done, push::Flow::Done);
        let excess = frame
            .state
            .partition()
            .basic_slice()
            .iter()
            .map(|&var| {
                let value = frame.state.primal().value(var).unwrap();
                let sides = kernel::at(&frame.pair.sides, var.slot(), push::SITE).unwrap();
                sides.excess(value)
            })
            .sum();
        (frame.state.partition().status(var).unwrap(), excess)
    }

    // Left where it is, it would be taken to a bound past the basic that stops it for good.
    #[test]
    fn a_superbasic_stopped_only_by_unusable_pivots_goes_on_to_a_usable_one() {
        let (status, excess) = stranded(8.0);

        assert!(matches!(status, partition::Status::Basic(_)), "{status:?}");
        assert!(excess > 0.0 && excess < 1e-8, "{excess}");
    }

    #[test]
    fn a_superbasic_whose_rounding_passes_the_tolerance_stays() {
        let (status, excess) = stranded(1e8);

        assert!(!matches!(status, partition::Status::Basic(_)), "{status:?}");
        assert_eq!(excess, 0.0);
    }

    // Pushes from a pair that holds `x0` of `x0 - x1 = 1` two above the bound it is classified at,
    // which takes `x1` below its own. Returns the two values.
    fn pushed(tolerance: f64) -> [f64; 2] {
        let program = fixture::program(
            &[(Some(0), None); 2],
            &[(vec![(0, 1), (1, -1)], (Some(1), Some(1)))],
            &[0; 2],
            0,
        );
        let point = barrier::Point {
            primal: vec![2.0, 1.0],
            dual: vec![0.0],
            reduced_costs: vec![0.0; 2],
            trend: vec![-5.0, 5.0, 0.0],
            residuals: barrier::Residuals {
                primal: 0.0,
                dual: 0.0,
                gap: 0.0,
                primal_objective: 0.0,
                dual_objective: 0.0,
            },
        };
        let session = session::Session::new(
            Arc::new(program.model.clone()),
            policy::SimplexPolicy::default(),
        );
        let problem = problem::Problem::read(&program.model, program.objective).unwrap();
        let pair = classify::Pair::read(&session, &problem, &point).unwrap();
        let owner = Some(slot::Var::from_slot(1));
        let mut frame = frame::Frame::new(&session, pair, &[owner]).unwrap();
        assert_eq!(frame.factor(None).unwrap(), frame::Factored::Yes);
        frame.settle().unwrap();
        let mut stats = basis_recovery::RecoveryStats::default();
        let mut clock = fixture::clock();
        let mut limits = push::Limits {
            cancel: None,
            clock: &mut clock,
            tolerance: numerical::Feasibility {
                primal: tolerance,
                ..session.policy().numerical.feasibility
            },
            stats: &mut stats,
        };

        let done = push::primal(&mut frame, &mut limits).unwrap();

        assert_eq!(done, push::Flow::Done);
        [0, 1].map(|slot| {
            let var = slot::Var::from_slot(slot);
            frame.state.primal().value(var).unwrap() / session.scaling().box_factor(var)
        })
    }

    #[test]
    fn a_variable_whose_bound_throws_the_basics_out_is_pushed_from_the_point() {
        assert_eq!(pushed(1e-12), [1.0, 0.0]);
    }

    #[test]
    fn a_variable_whose_bound_leaves_the_basics_near_theirs_stays_there() {
        assert_eq!(pushed(1e-9), [0.0, -1.0]);
    }

    fn first(offers: &[(u8, f64, f64)], slack: f64, reach: f64) -> Option<push::Block<u8>> {
        let mut blocks = push::Blocks::new();
        blocks.start(slack, reach);
        for &(key, pivot, room) in offers {
            blocks.offer(key, pivot, room);
        }
        blocks.first()
    }

    #[test]
    fn a_near_tie_goes_to_the_larger_pivot_and_a_nearer_end_to_none() {
        let mut offers = [(0, 0.01, 0.001), (1, -2.0, 0.2000001), (2, 5.0, 9.0)];

        for _ in 0..2 {
            let block = first(&offers, 1e-6, 10.0).unwrap();
            assert_eq!((block.key, block.pivot), (1, -2.0));
            assert_eq!(first(&offers, 0.0, 10.0).unwrap().key, 0);
            assert_eq!(first(&offers, 1e-6, 0.05), None);
            // Offered first, the far limit is kept until a nearer one passes it.
            offers.reverse();
        }
        assert_eq!(first(&[], 1e-6, f64::INFINITY), None);
    }
}
