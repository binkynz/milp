//! Count what a bound's correction did by kind of operation and by width alongside its last refusal cause, because a refused correction does as much work as one that holds, its operations differ by orders of magnitude, and a caller's shift runs only for specific refusal causes.

use milp_core::clock;
use milp_exact::integer;

use crate::{counter, session};

pub(crate) const C384_INT_WEIGHT: u64 = 3;
pub(crate) const C384_KERNEL_WEIGHT: u64 = 12;
pub(crate) const C384_FRAC_WEIGHT: u64 = 84;
pub(crate) const CWIDE_INT_WEIGHT: u64 = 14;
pub(crate) const CWIDE_KERNEL_WEIGHT: u64 = 38;
pub(crate) const CWIDE_FRAC_WEIGHT: u64 = 58;

// What an evaluation may still spend. `planned` is what the open budget frames leave, and decides
// what is worth starting. `stop` is what an outer stop leaves where that is less: it may come from
// the global work limit, so it only ever ends work already under way. Effort is recorded at the
// weights it is counted at here, so work ended by the stop leaves its frame expired, and nothing
// after it is decided otherwise than under a later stop.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    planned: Option<u64>,
    stop: Option<u64>,
    weights: clock::FamilyWeights,
}

impl Budget {
    // None where no frame is open.
    pub(crate) fn from_clock(clock: &mut clock::DetClock) -> Option<Budget> {
        if clock.frame_depth() == 0 {
            return None;
        }
        let planned = clock.frame_budget_remaining_sub_ticks();
        let weights = clock.weights();
        let left = clock
            .push_stop_frame_sub_ticks(u64::MAX)
            .stop_remaining_sub_ticks();
        Some(Budget {
            planned,
            stop: planned.is_none_or(|planned| left < planned).then_some(left),
            weights,
        })
    }

    // Only the stop, for an evaluation no budget frame plans; none where no stop is nearer than
    // the budget.
    pub(crate) fn stop_from_clock(clock: &mut clock::DetClock) -> Option<Budget> {
        Budget::from_clock(clock)
            .filter(|budget| budget.stop.is_some())
            .map(|budget| Budget {
                planned: None,
                ..budget
            })
    }

    pub(crate) fn weights(self) -> clock::FamilyWeights {
        self.weights
    }

    pub(crate) fn consume(self, sub_ticks: u64) -> Budget {
        let left = |cap: u64| cap.saturating_sub(sub_ticks);
        Budget {
            planned: self.planned.map(left),
            stop: self.stop.map(left),
            weights: self.weights,
        }
    }

    // Whether the evaluation has reached its budget or the stop.
    pub(crate) fn exceeded(self, model_pass: counter::Pass, effort: &Effort) -> bool {
        self.planned
            .is_some_and(|planned| effort.sub_ticks(model_pass, self.weights) >= planned)
            || self.stopped(effort)
    }

    // Whether the correction ends here: at its budget or the stop, or once the budget refused a
    // step its allowance.
    pub(crate) fn ends(self, model_pass: counter::Pass, effort: &Effort) -> bool {
        (self.planned.is_some() && effort.refusal() == Some(Refusal::Allowance))
            || self.exceeded(model_pass, effort)
    }

    // Whether the stop is reached. The bound's own pass is left out, as not every caller records
    // it with the effort.
    pub(crate) fn stopped(self, effort: &Effort) -> bool {
        self.stop
            .is_some_and(|stop| effort.sub_ticks(counter::Pass::NONE, self.weights) >= stop)
    }

    // Nothing, with the allowance refused, where the stop is reached.
    pub(crate) fn halt(budget: Option<Budget>, effort: &mut Effort) -> Option<()> {
        if budget.is_some_and(|budget| budget.stopped(effort)) {
            effort.refuse(Refusal::Allowance);
            return None;
        }
        Some(())
    }

    // The entry updates a kernel may be started for, whatever stop is open.
    pub(crate) fn kernel_allowance<I: integer::Integer>(
        self,
        model_pass: counter::Pass,
        effort: &Effort,
    ) -> u64 {
        let Some(planned) = self.planned else {
            return u64::MAX;
        };
        let left = planned.saturating_sub(effort.sub_ticks(model_pass, self.weights));
        let (family, weight) = if I::CORRECTION_ONLY {
            (clock::CounterFamily::CorrectionWide, CWIDE_KERNEL_WEIGHT)
        } else {
            (clock::CounterFamily::Correction384, C384_KERNEL_WEIGHT)
        };
        let per_op = weight.saturating_mul(u64::from(self.weights.rate(family)).max(1));
        left / per_op.max(1)
    }
}

// The correction's work in one evaluation. Width-free: the plain passes over the columns and
// their nonzeros that recompute the reduced costs, priced as the bound's own pass, and the entries
// its bookkeeping scanned (lists, signs, positions, terms copied, residues stepped modulo a
// machine prime). In each width (the 384-bit integer, its coarser-grid retries included, and the
// correction-only wide one): the kernels' elimination steps, each an entry updated by two
// products, a difference and an exact division; the fraction operations, each brought to lowest
// terms or divided exactly; and the plain integer operations on entries, each a product, a sum or
// a copy. Every count saturates. Beside the counts, the exit that last refused a step, which
// a refused reading keeps as its cause.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ScanCounts {
    passed: u64,
    scanned: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WidthOps {
    pub(crate) kernel: u64,
    pub(crate) fraction: u64,
    pub(crate) integer: u64,
}

impl WidthOps {
    fn total(self) -> u64 {
        self.kernel
            .saturating_add(self.fraction)
            .saturating_add(self.integer)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Effort {
    scans: ScanCounts,
    narrow: WidthOps,
    wide: WidthOps,
    refusal: Option<Refusal>,
    // The first broken invariant of a step, which reads as refused until its evaluation ends.
    fault: Option<session::InvariantError>,
}

// The exit that refused a correction: a kernel past the size cap or past the work its rounds
// still allow, one whose Hadamard bound leaves the wide integer's range, equations that
// contradict each other (a row left with nothing but a nonzero right-hand side, or the
// residues' check), an exact step that left the integer's range, the rounds' cap, or a steering
// side picked again after every torn solve stayed in range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    Size,
    Allowance,
    Hadamard,
    Contradiction,
    Width,
    Rounds,
    Steering,
}

impl Effort {
    // The passes that recompute reduced costs, as the bound's pass is counted.
    pub(crate) fn pass(&self) -> counter::Pass {
        counter::Pass::over(self.scans.passed)
    }

    // The bookkeeping's entries, as from-scratch passes are counted.
    pub(crate) fn scan(&self) -> counter::Pass {
        counter::Pass::over(self.scans.scanned)
    }

    // The kernel, fraction and integer counts in the 384-bit integer.
    pub(crate) fn narrow(&self) -> WidthOps {
        self.narrow
    }

    // The same counts in the correction-only wide integer.
    pub(crate) fn wide(&self) -> WidthOps {
        self.wide
    }

    // Every kernel, fraction and integer operation at either width, for a stage counted as one.
    pub(crate) fn operations(&self) -> u64 {
        self.narrow.total().saturating_add(self.wide.total())
    }

    // The exit that last refused a step, if any did.
    pub(crate) fn refusal(&self) -> Option<Refusal> {
        self.refusal
    }

    // A step refused, the latest exit replacing any earlier one.
    pub(crate) fn refuse(&mut self, refusal: Refusal) {
        self.refusal = Some(refusal);
    }

    // An invariant broken by a step, for the evaluation to end on once its exits unwind.
    pub(crate) fn fail(&mut self, fault: session::InvariantError) {
        self.fault = self.fault.or(Some(fault));
    }

    // The first broken invariant, if a step met one.
    pub(crate) fn sound(&self) -> Result<(), session::InvariantError> {
        self.fault.map_or(Ok(()), Err)
    }

    // What `step` gave, or the refusal it made itself: none where an exact value left the integer's
    // range, which names no cause. An earlier refusal stands where the step made none.
    pub(crate) fn caused<T>(
        &mut self,
        step: impl FnOnce(&mut Effort) -> Option<T>,
    ) -> Result<T, Option<Refusal>> {
        let earlier = self.refusal.take();
        let result = step(self);
        let cause = self.refusal;
        self.refusal = cause.or(earlier);
        result.ok_or(cause)
    }

    // No exit read yet, for a pass whose own refusal must not inherit an earlier pass's.
    pub(crate) fn unrefused(&mut self) {
        self.refusal = None;
    }

    pub(crate) fn passed(&mut self, count: u64) {
        self.scans.passed = self.scans.passed.saturating_add(count);
    }

    pub(crate) fn scanned(&mut self, count: u64) {
        self.scans.scanned = self.scans.scanned.saturating_add(count);
    }

    pub(crate) fn kernel<I: integer::Integer>(&mut self, count: u64) {
        let counter = if I::CORRECTION_ONLY {
            &mut self.wide.kernel
        } else {
            &mut self.narrow.kernel
        };
        *counter = counter.saturating_add(count);
    }

    pub(crate) fn fraction<I: integer::Integer>(&mut self, count: u64) {
        let counter = if I::CORRECTION_ONLY {
            &mut self.wide.fraction
        } else {
            &mut self.narrow.fraction
        };
        *counter = counter.saturating_add(count);
    }

    pub(crate) fn integer<I: integer::Integer>(&mut self, count: u64) {
        let counter = if I::CORRECTION_ONLY {
            &mut self.wide.integer
        } else {
            &mut self.narrow.integer
        };
        *counter = counter.saturating_add(count);
    }

    // A length as a count.
    pub(crate) fn count(length: usize) -> u64 {
        u64::try_from(length).unwrap_or(u64::MAX)
    }

    // Unweighted `Engine`, `Correction384`, and `CorrectionWide` operation counts for this
    // evaluation's pass and correction effort.
    pub(crate) fn clock_ops(&self, model_pass: counter::Pass) -> (u64, u64, u64) {
        let engine_ops = model_pass
            .count()
            .saturating_add(self.pass().count())
            .saturating_mul(2)
            .saturating_add(self.scan().count());
        let (ops_384, ops_wide) = self.correction_ops();
        (engine_ops, ops_384, ops_wide)
    }

    pub(crate) fn sub_ticks(
        &self,
        model_pass: counter::Pass,
        weights: clock::FamilyWeights,
    ) -> u64 {
        let (engine_ops, ops_384, ops_wide) = self.clock_ops(model_pass);
        weights
            .charge_for(clock::CounterFamily::Engine, engine_ops)
            .saturating_add(weights.charge_for(clock::CounterFamily::Correction384, ops_384))
            .saturating_add(weights.charge_for(clock::CounterFamily::CorrectionWide, ops_wide))
    }

    pub(crate) fn correction_ops(&self) -> (u64, u64) {
        let ops_384 = self
            .narrow
            .integer
            .saturating_mul(C384_INT_WEIGHT)
            .saturating_add(self.narrow.kernel.saturating_mul(C384_KERNEL_WEIGHT))
            .saturating_add(self.narrow.fraction.saturating_mul(C384_FRAC_WEIGHT));
        let ops_wide = self
            .wide
            .integer
            .saturating_mul(CWIDE_INT_WEIGHT)
            .saturating_add(self.wide.kernel.saturating_mul(CWIDE_KERNEL_WEIGHT))
            .saturating_add(self.wide.fraction.saturating_mul(CWIDE_FRAC_WEIGHT));
        (ops_384, ops_wide)
    }
}

impl Refusal {
    // Whether a run whose values all fit its integer meets this same exit in any wider one: the
    // work caps count entries, not bits, and a contradiction or a sign is exact. Hadamard's bound
    // and the range itself depend on the width.
    pub(crate) fn at_any_width(self) -> bool {
        matches!(
            self,
            Refusal::Size
                | Refusal::Allowance
                | Refusal::Contradiction
                | Refusal::Rounds
                | Refusal::Steering
        )
    }

    // Whether a caller's request may shift the reading instead: the correction asked for
    // equalities a sign-feasible dual point need not meet, or its kernel alone was out of reach,
    // by its size or by the work its rounds still allowed. The shift reads the reading's own
    // multipliers, so a correction given up for its cost loses no bound the shift gives.
    pub(crate) fn shifts(self) -> bool {
        matches!(
            self,
            Refusal::Size | Refusal::Allowance | Refusal::Hadamard | Refusal::Contradiction
        )
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_exact::wide;

    use crate::bound::effort;
    use crate::{counter, session};

    fn clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default())
    }

    #[test]
    fn a_stop_ends_work_and_leaves_what_is_planned_as_it_was() {
        let mut clk = clock();
        assert!(effort::Budget::from_clock(&mut clk).is_none());

        let none = effort::Effort::default();
        let mut some = effort::Effort::default();
        some.kernel::<wide::Wide>(100);
        let spent = some.sub_ticks(counter::Pass::NONE, clk.weights());

        // Under one budget, no stop, a late one or a near one plans the same.
        let mut frame = clk.push_frame_sub_ticks(spent * 10);
        let clk = frame.clock_mut();
        let read = |clk: &mut clock::DetClock| {
            let budget = effort::Budget::from_clock(clk).unwrap();
            let planned = [&none, &some]
                .map(|done| budget.kernel_allowance::<wide::Wide>(counter::Pass::NONE, done));
            (planned, budget.exceeded(counter::Pass::NONE, &some))
        };
        let (planned, ended) = read(clk);
        assert!(!ended);
        for (stop, ends) in [(spent * 20, false), (spent + 1, false), (spent, true)] {
            let mut stopped = clk.push_stop_frame_sub_ticks(stop);
            assert_eq!(read(stopped.clock_mut()), (planned, ends), "{stop}");
        }
    }

    #[test]
    fn a_stop_alone_caps_no_kernel_and_turns_no_refused_allowance_into_an_end() {
        let mut clk = clock();
        let mut frame = clk.push_stop_frame_sub_ticks(1 << 40);
        let budget = effort::Budget::from_clock(frame.clock_mut()).unwrap();
        let mut refused = effort::Effort::default();
        refused.refuse(effort::Refusal::Allowance);
        let allowance = budget.kernel_allowance::<wide::Wide>(counter::Pass::NONE, &refused);
        assert_eq!(allowance, u64::MAX);
        assert!(!budget.ends(counter::Pass::NONE, &refused));

        let mut planned = clock();
        let mut frame = planned.push_frame_sub_ticks(1 << 40);
        let budget = effort::Budget::from_clock(frame.clock_mut()).unwrap();
        assert!(budget.ends(counter::Pass::NONE, &refused));
        assert!(effort::Budget::stop_from_clock(frame.clock_mut()).is_none());
    }

    #[test]
    fn a_fault_outlives_later_ones_and_every_refusal() {
        let fault = |at| session::InvariantError { at };
        let mut effort = effort::Effort::default();
        assert_eq!(effort.sound(), Ok(()));

        let refused = effort.caused(|effort| {
            effort.fail(fault(&"first"));
            None::<()>
        });
        assert_eq!(refused, Err(None));
        effort.fail(fault(&"second"));
        effort.unrefused();
        assert_eq!(effort.sound(), Err(fault(&"first")));
    }
}
