//! Mod-2 parity form for {0,1/2}-Chvátal-Gomory separation.
//!
//! # References
//!
//! - Alberto Caprara, Matteo Fischetti (1996). {0,½}-Chvátal-Gomory cuts. Mathematical Programming 74(3):221-235.
//! - Arie M. C. A. Koster, Adrian Zymolka, Manuel Kutschka (2009). Algorithms to separate {0,½}-Chvátal-Gomory cuts. Algorithmica 55(2):375-391.

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Parity {
    columns: Vec<u64>,
    rows: Vec<u64>,
    remainder: Remainder,
}

impl Parity {
    pub(crate) fn new(base: Base, slots: &[Slot], remainder: Remainder, shape: Shape) -> Parity {
        Parity {
            columns: Parity::bits(slots.iter().map(|slot| slot.get()), shape.slots()),
            rows: Parity::bits([base.get()], shape.bases()),
            remainder,
        }
    }

    pub(crate) fn has(&self, slot: Slot) -> bool {
        Parity::test(&self.columns, slot.get())
    }

    pub(crate) fn remainder(&self) -> Remainder {
        self.remainder
    }

    pub(crate) fn plus(&self, other: &Parity) -> Parity {
        let xor = |left: &[u64], right: &[u64]| {
            left.iter()
                .zip(right)
                .map(|(left, right)| left ^ right)
                .collect()
        };

        Parity {
            columns: xor(&self.columns, &other.columns),
            rows: xor(&self.rows, &other.rows),
            remainder: self.remainder.plus(other.remainder),
        }
    }

    pub(crate) fn columns(&self) -> impl Iterator<Item = Slot> + '_ {
        Parity::ones(&self.columns).map(Slot::new)
    }

    pub(crate) fn rows(&self) -> impl Iterator<Item = Base> + '_ {
        Parity::ones(&self.rows).map(Base::new)
    }

    fn bits(ones: impl IntoIterator<Item = usize>, width: usize) -> Vec<u64> {
        ones.into_iter()
            .fold(vec![0_u64; width.div_ceil(64)], |mut words, one| {
                if let Some(word) = words.get_mut(one / 64) {
                    *word |= 1 << (one % 64);
                }
                words
            })
    }

    fn test(words: &[u64], one: usize) -> bool {
        words
            .get(one / 64)
            .is_some_and(|word| word & (1 << (one % 64)) != 0)
    }

    fn ones(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
        words.iter().enumerate().flat_map(|(at, word)| {
            (0..64)
                .filter(move |bit| word & (1 << bit) != 0)
                .map(move |bit| at * 64 + bit)
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Base(usize);

impl Base {
    pub(crate) fn new(position: usize) -> Base {
        Base(position)
    }

    pub(crate) fn get(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Remainder {
    Even,
    Odd,
}

impl Remainder {
    pub(crate) fn of(value: i128) -> Remainder {
        match value.rem_euclid(2) {
            0 => Remainder::Even,
            _ => Remainder::Odd,
        }
    }

    pub(crate) fn plus(self, other: Remainder) -> Remainder {
        match self == other {
            true => Remainder::Even,
            false => Remainder::Odd,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    bases: usize,
    slots: usize,
}

impl Shape {
    pub(crate) fn new(bases: usize, slots: usize) -> Shape {
        Shape { bases, slots }
    }

    pub(crate) fn bases(&self) -> usize {
        self.bases
    }

    pub(crate) fn slots(&self) -> usize {
        self.slots
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Slot(usize);

impl Slot {
    pub(crate) fn new(position: usize) -> Slot {
        Slot(position)
    }

    pub(crate) fn get(self) -> usize {
        self.0
    }
}
