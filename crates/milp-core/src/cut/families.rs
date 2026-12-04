//! Active cutting-plane separator family selection and root-loop enablement mode.

use crate::cut;

/// Set of cutting-plane separator families enabled at each level's root, stored as a bitmask.
///
/// [`Families::of`] with [`Mode::On`] enables [`cut::Family::STANDARD`]; optional families such
/// as Gomory or implied-bound cuts run only after being added via [`Families::with`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Families {
    members: u8,
}

impl Families {
    /// Creates a family set from `mode`: standard families for [`Mode::On`], empty for [`Mode::Off`].
    pub fn of(mode: Mode) -> Families {
        let members = match mode {
            Mode::On => cut::Family::STANDARD
                .into_iter()
                .fold(0, |members, family| members | Families::bit(family)),
            Mode::Off => 0,
        };

        Families { members }
    }

    /// Returns a copy with `family` enabled.
    pub fn with(self, family: cut::Family) -> Families {
        Families {
            members: self.members | Families::bit(family),
        }
    }

    /// Returns a copy with `family` disabled.
    pub fn without(self, family: cut::Family) -> Families {
        Families {
            members: self.members & !Families::bit(family),
        }
    }

    /// Returns whether `family` is enabled in this set.
    pub fn runs(self, family: cut::Family) -> bool {
        self.members & Families::bit(family) != 0
    }

    /// Returns whether no separator family is enabled.
    pub fn is_empty(self) -> bool {
        self.members == 0
    }

    fn bit(family: cut::Family) -> u8 {
        1 << family as u8
    }
}

/// Whether each level's root runs the standard cutting-plane loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Run the standard cutting-plane families (`cut::Family::STANDARD`).
    On,
    /// Disable cutting-plane separation by default.
    Off,
}
