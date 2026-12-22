//! Role-typed deadline frames separating planning budgets from hard stops.

use crate::clock;

/// RAII frame opened with a planning budget and an optional hard stop.
///
/// Always has a budget, so [`BudgetFrame::budget_remaining_sub_ticks`] needs no `Option`.
/// Dropping or finishing the frame restores the enclosing [`clock::ClockStack`] depth.
#[must_use = "dropping the frame immediately lifts its caps"]
#[derive(Debug)]
pub struct BudgetFrame<'a> {
    pub(super) frame: clock::ClockFrame<'a>,
    pub(super) budget_deadline_sub_ticks: u64,
}

impl BudgetFrame<'_> {
    /// Returns the planning budget left in sub-ticks: the tightest enclosing budget deadline
    /// minus the work spent, or `0` once exhausted.
    ///
    /// Stop caps are excluded, so the value never depends on the global work limit.
    #[must_use]
    pub const fn budget_remaining_sub_ticks(&self) -> u64 {
        self.budget_deadline_sub_ticks
            .saturating_sub(self.frame.clock.spent_sub_ticks())
    }
}

/// RAII frame opened with a hard stop only.
///
/// The stop may derive from the global work limit, so this type has no budget accessor:
///
/// ```compile_fail,E0599
/// use milp_core::clock;
///
/// let weights = clock::FamilyWeights::default();
/// let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
/// let frame = clk.push_typed_stop_frame_sub_ticks(10);
/// frame.budget_remaining_sub_ticks();
/// ```
///
/// Dropping or finishing the frame restores the enclosing [`clock::ClockStack`] depth.
#[must_use = "dropping the frame immediately lifts its stop"]
#[derive(Debug)]
pub struct StopFrame<'a> {
    pub(super) frame: clock::ClockFrame<'a>,
}

macro_rules! impl_shared_frame_methods {
    ($frame:ident) => {
        impl $frame<'_> {
            /// Records `count` operations in `family` on the underlying worker clock.
            pub fn record(&mut self, family: clock::CounterFamily, count: u64) {
                self.frame.record(family, count);
            }

            /// Saturatingly advances sub-ticks by `ops << shift` on the underlying worker clock.
            pub fn tick(&mut self, ops: u64, shift: u32) {
                self.frame.tick(ops, shift);
            }

            /// Saturatingly adds `sub_ticks` directly to the underlying worker clock.
            pub fn charge_sub_ticks(&mut self, sub_ticks: u64) {
                self.frame.charge_sub_ticks(sub_ticks);
            }

            /// Returns a read-only [`clock::ClockView`] of the underlying worker clock.
            pub fn view(&self) -> clock::ClockView<'_> {
                self.frame.view()
            }

            /// Returns `true` once the work spent reaches this frame's effective deadline.
            #[must_use]
            pub const fn is_expired(&self) -> bool {
                self.frame.is_expired()
            }

            /// Returns the sub-ticks elapsed since this frame was pushed.
            #[must_use]
            pub const fn elapsed_sub_ticks(&self) -> u64 {
                self.frame.elapsed_sub_ticks()
            }

            /// Returns the current [`clock::ClockStack`] nesting depth including this frame.
            #[must_use]
            pub fn depth(&self) -> usize {
                self.frame.depth()
            }

            /// Returns [`clock::ClockFrame::stop_remaining_sub_ticks`]: a hard ceiling to forward
            /// into an isolated child clock, never an input to planning decisions.
            #[must_use]
            pub const fn stop_remaining_sub_ticks(&self) -> u64 {
                self.frame.stop_remaining_sub_ticks()
            }

            /// Opens a nested [`BudgetFrame`]; see
            /// [`clock::DetClock::push_budget_frame_sub_ticks`].
            pub fn push_budget_frame_sub_ticks(
                &mut self,
                budget_sub_ticks: u64,
                stop_sub_ticks: Option<u64>,
            ) -> BudgetFrame<'_> {
                self.clock_mut()
                    .push_budget_frame_sub_ticks(budget_sub_ticks, stop_sub_ticks)
            }

            /// Opens a nested [`StopFrame`]; see
            /// [`clock::DetClock::push_typed_stop_frame_sub_ticks`].
            pub fn push_typed_stop_frame_sub_ticks(
                &mut self,
                stop_sub_ticks: u64,
            ) -> StopFrame<'_> {
                self.clock_mut()
                    .push_typed_stop_frame_sub_ticks(stop_sub_ticks)
            }

            /// Enters an isolated [`clock::DummyClockGuard`] without disturbing this frame.
            pub fn enter_dummy(&mut self) -> clock::DummyClockGuard<'_> {
                self.frame.enter_dummy()
            }

            /// Returns a mutable reference to the underlying [`clock::DetClock`].
            pub fn clock_mut(&mut self) -> &mut clock::DetClock {
                self.frame.clock_mut()
            }

            /// Closes this frame and returns the sub-ticks elapsed inside it.
            pub fn finish(self) -> u64 {
                self.frame.finish()
            }
        }
    };
}

impl_shared_frame_methods!(BudgetFrame);
impl_shared_frame_methods!(StopFrame);
