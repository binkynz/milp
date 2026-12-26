//! Coordinates of the posed system, one type for each space.
//!
//! A form row is a model row in one pose and a model column in the other, and elimination renumbers
//! both, so a number alone does not say what it counts. [`slot::Row`](crate::slot::Row) and
//! [`slot::Var`](crate::slot::Var) stay with the model. Numbers of panels, and bounds of runs of
//! places, are plain integers.

use milp_core::index;

macro_rules! coordinate {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
        #[repr(transparent)]
        pub(super) struct $name(u32);

        impl $name {
            /// Stands for no coordinate, and sorts after all of them.
            pub(super) const NONE: $name = $name(u32::MAX);

            /// Every coordinate from the first on.
            pub(super) fn all() -> impl Iterator<Item = $name> {
                (0_u32..).map($name)
            }

            pub(super) const fn get(self) -> u32 {
                self.0
            }
        }

        impl index::Key for $name {
            #[inline]
            fn slot(self) -> usize {
                self.0 as usize
            }

            #[inline]
            fn from_slot(slot: u32) -> $name {
                $name(slot)
            }
        }
    };
}

coordinate! {
    /// An equation of the form. The columns left out of the normal equations follow the last one,
    /// as further vertices of their graph.
    EqIdx
}

coordinate! {
    /// A column of the form.
    ColIdx
}

coordinate! {
    /// A place in the elimination order.
    PermIdx
}
