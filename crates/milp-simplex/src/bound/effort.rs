//! Count what a bound's correction did by kind of operation and by width alongside its last refusal cause, because a refused correction does as much work as one that holds, its operations differ by orders of magnitude, and a caller's shift runs only for specific refusal causes.

use milp_exact::integer;

use crate::counter;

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
}

impl Refusal {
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
