//! Settings and allowance-drawing policies for post-member polish passes.

use milp_core::control::work;
use milp_core::model::ratio;

use crate::member::{guided_repair, rescue};
use crate::portfolio::method;
use crate::state;

/// Configuration for the post-member polish passes (rival construction, improvement, cover-drop,
/// second-run triggers, allowance drawing, and optional guided repair).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Settings {
    /// Whether the construction pass runs as a rival to the level's incumbent.
    pub seed: Switch,
    /// Whether single-column incumbent improvement runs.
    pub improve: Switch,
    /// Whether the open-and-close cover-drop move runs.
    pub moves: Switch,
    /// Reading cap for construction in multiples of problem nonzeros.
    pub seed_readings: u64,
    /// Reading cap for incumbent improvement in multiples of problem nonzeros.
    pub improve_readings: u64,
    /// Reading cap for cover-drop moves in multiples of problem nonzeros.
    pub move_readings: u64,
    /// Ordering of cover-drop relative to improvement and rival construction.
    pub order: Order,
    /// Whether passes repeat once when a later pass lowered the incumbent value.
    pub again: Again,
    /// Whether a first incumbent found after the move counts as lowered for repeat passes.
    pub first: First,
    /// Allowance-drawing policy bounding selected polish passes against past-work allowance.
    pub draw: Draw,
    /// Whether non-Lagrangian guided weighted-violation repair runs before classic polish passes.
    pub guided_repair: guided_repair::Switch,
    /// Whether post-member feasibility and objective-cutoff jump rescue runs on open levels.
    pub rescue: rescue::Switch,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            seed: Switch::On,
            improve: Switch::On,
            moves: Switch::On,
            seed_readings: 8,
            improve_readings: 16,
            move_readings: 16,
            order: Order::Improve,
            again: Again::Off,
            first: First::Unlowered,
            draw: Draw::default(),
            guided_repair: guided_repair::Switch::Off,
            rescue: rescue::Switch::Off,
        }
    }
}

/// Controls which polish passes draw from the job's past-work allowance, on which levels, and up
/// to what share of the remaining allowance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Draw {
    /// Subset of polish passes that draw from the allowance.
    pub passes: Passes,
    /// Level admission gate controlling when drawing applies.
    pub gate: Gate,
    /// Optional fraction of remaining allowance usable at one level (`None` means all of it).
    pub cap: Option<ratio::Ratio>,
}

impl Default for Draw {
    fn default() -> Draw {
        Draw {
            passes: Passes::Off,
            gate: Gate::Any,
            cap: None,
        }
    }
}

impl Draw {
    /// Returns the maximum units one level's drawing passes may take from remaining allowance `beyond`.
    pub fn most(self, beyond: work::Units) -> work::Units {
        match self.cap {
            Some(cap) => beyond.portion(
                u64::from(cap.numerator()),
                u64::from(cap.denominator().get()),
            ),
            None => beyond,
        }
    }

    /// Returns remaining room for a pass in `part`, or `None` when it runs outside the allowance.
    pub fn room(
        self,
        part: Part,
        admitted: Admitted,
        most: work::Units,
        drawn: work::Units,
    ) -> Option<work::Units> {
        match (self.passes.draws(part), admitted) {
            (true, Admitted::Drawing) => Some(most.less(drawn)),
            (false, _) | (_, Admitted::Free) => None,
        }
    }
}

/// Whether a level's drawing passes are bounded by the past-work allowance or run free.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Admitted {
    /// Passes draw from the job's past-work allowance.
    Drawing,
    /// Passes run to their own reading limits outside the allowance.
    Free,
}

/// Level gate determining when drawing polish passes consume the past-work allowance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gate {
    /// Draw on every level.
    Any,
    /// Draw on levels whose own spent work reached their initial level share.
    Spent,
    /// Draw on levels that already hold an incumbent.
    Held,
    /// Draw on levels with at least one earlier level held.
    Later,
}

impl Gate {
    /// Evaluates whether `state` (which opened at `opened` total spent units) is admitted to draw.
    pub fn admits<D>(self, state: &state::MipState<D>, opened: work::Units) -> Admitted
    where
        D: state::Domain<Method = method::Kind>,
    {
        let admitted = match self {
            Gate::Any => true,
            Gate::Spent => state
                .share()
                .is_none_or(|share| state.spent().less(opened) >= share),
            Gate::Held => state.value().is_some(),
            Gate::Later => !state.held().is_empty(),
        };

        match admitted {
            true => Admitted::Drawing,
            false => Admitted::Free,
        }
    }
}

/// Category of post-member polish pass requesting room from [`Draw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// First run of improvement, cover-drop, open-drop, and steered best-point polish.
    First,
    /// Construction rival pass and polishing of its candidates.
    Rival,
    /// Second-run polish passes triggered after a later pass lowered the incumbent.
    Again,
}

/// Subset of post-member polish passes that draw from the job's past-work allowance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Passes {
    /// No polish pass draws from the allowance.
    Off,
    /// Every polish pass draws from the allowance.
    Every,
    /// Only the second run (`Part::Again`) draws from the allowance.
    Again,
    /// Only the construction rival pass (`Part::Rival`) draws from the allowance.
    Rival,
}

impl Passes {
    /// Returns `true` when passes in `part` draw from the allowance under this policy.
    pub fn draws(self, part: Part) -> bool {
        match self {
            Passes::Off => false,
            Passes::Every => true,
            Passes::Again => part == Part::Again,
            Passes::Rival => part == Part::Rival,
        }
    }
}

/// Whether post-member polish repeats after a later pass lowers the incumbent value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Again {
    /// Never repeat polish passes.
    Off,
    /// Repeat improvement, cover-drop move, and open-drop once.
    Improved,
    /// Repeat improvement and open-drop once without re-running cover-drop.
    Unmoved,
}

/// Whether a first incumbent found after the cover-drop move counts as a lowered value for [`Again`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum First {
    /// Only levels that already held an incumbent before the move trigger a repeat pass.
    Unlowered,
    /// Obtaining a first incumbent after the move also triggers the repeat pass.
    Lowered,
}

/// Relative order of cover-drop move versus improvement and rival construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    /// Run improvement and construction rival first, then cover-drop.
    Improve,
    /// Run cover-drop first, then improvement and construction rival.
    Move,
}

/// Outcome of a past-allowance-bounded post-member pass.
///
/// Returning [`PassOutcome::ExhaustedPast`] informs the coordinator that the pass was truncated by
/// or could not afford the remaining past-work allowance, so subsequent passes halt immediately to
/// preserve strict prefix determinism across budget sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassOutcome {
    /// Pass ran within its structural caps without being truncated by the past-work allowance.
    Completed(work::Units),
    /// Pass was truncated by or could not afford the remaining past-work allowance.
    ExhaustedPast(work::Units),
}

impl PassOutcome {
    /// Returns the deterministic work units spent by the pass.
    pub const fn spent(self) -> work::Units {
        match self {
            PassOutcome::Completed(units) | PassOutcome::ExhaustedPast(units) => units,
        }
    }

    /// Returns `true` when the pass exhausted or was truncated by the past-work allowance.
    pub const fn is_exhausted_past(self) -> bool {
        matches!(self, PassOutcome::ExhaustedPast(_))
    }
}

/// Two-state enable/disable switch for individual post-member polish passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Switch {
    /// Pass is enabled.
    On,
    /// Pass is disabled.
    Off,
}
