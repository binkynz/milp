//! Deterministic test fixtures, generators, and brute-force oracles shared across workspace tests.

pub mod blocked;
pub mod charge;
pub mod covering;
pub mod cycle;
pub mod enumerator;
pub mod grouping;
pub mod lexicographic;
pub mod maximum;
pub mod mixed;
pub mod refusing;
pub mod shared;
pub mod tied;
pub mod veto;

pub mod accepting {
    //! An always-accepting space and hold-lowering stub for unit and integration tests.

    use crate::certificate::proof;
    use crate::control::work;
    use crate::invariant;
    use crate::model::{column, level, row};
    use crate::space::{self, acceptor, hold, point, solution};

    /// Accepts every point as its witness at one rank, with no-op level holds and caps.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Accepting;

    impl acceptor::Acceptor for Accepting {
        type Witness = point::Point;

        fn accept(
            &self,
            point: &point::Point,
            _meter: &mut work::Meter,
        ) -> Result<proof::Accepted<point::Point>, acceptor::Refusal> {
            Ok(proof::Accepted::new(point.clone(), self.rank(point)))
        }

        fn rank(&self, _witness: &point::Point) -> solution::Rank {
            solution::Rank::new(Vec::<i128>::new(), Vec::new())
        }
    }

    impl hold::HoldLowering for Accepting {
        fn hold(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn cap(&self, _level: level::Id, _value: i128) -> Result<hold::Effect, invariant::Error> {
            Ok(hold::Effect::new(Vec::new(), Vec::new()))
        }

        fn support(&self, _level: level::Id) -> (Vec<column::Id>, Vec<row::Id>) {
            (Vec::new(), Vec::new())
        }
    }

    impl space::Space for Accepting {}
}

pub mod binaries {
    //! Minimal binary-column problem constructor for LP and map tests.

    use milp_simplex::column;

    use crate::model::column as core_column;
    use crate::model::{builder, problem};

    /// A problem of binary integer columns and one unit-sum objective with no rows.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Binaries {
        count: u32,
    }

    impl Binaries {
        /// Creates a generator for `count` binary variables.
        pub fn new(count: u32) -> Binaries {
            Binaries { count }
        }

        /// Builds the binary problem, returning `None` if construction fails.
        pub fn problem(&self) -> Option<problem::MipProblem> {
            let mut built = builder::Builder::new();
            let binary = column::Bounds::new(0, 1).ok()?;
            for _ in 0..self.count {
                built
                    .column(binary, core_column::Integrality::Integer)
                    .ok()?;
            }
            built
                .objective(
                    (0..self.count)
                        .map(|slot| (core_column::Id::new(slot), 1))
                        .collect(),
                )
                .ok()?;

            Some(built.build())
        }
    }
}

pub mod columns {
    //! Engine column-id minter for unit tests.

    use milp_simplex::column;
    use milp_simplex::model::builder;

    /// Mints simplex column identifiers up to a requested slot through the model builder.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Columns {
        bounds: column::Bounds,
    }

    impl Columns {
        /// Creates a column-id minter with uniform box `bounds`.
        pub fn new(bounds: column::Bounds) -> Columns {
            Columns { bounds }
        }

        /// Returns the simplex column id minted at zero-based `slot`.
        pub fn at(&self, slot: u32) -> Option<column::Id> {
            let mut builder = builder::Builder::new();
            let columns: Option<Vec<column::Id>> = (0..=slot)
                .map(|_| builder.column(self.bounds).ok())
                .collect();

            columns?.last().copied()
        }
    }
}

pub mod lowered {
    //! Fixed emitted-problem test double with a controlled entry-read count.

    use crate::model::problem;
    use crate::space::method;

    /// Emitted problem wrapper reporting a caller-specified `read` count.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Lowered {
        problem: problem::MipProblem,
        read: u64,
    }

    impl Lowered {
        /// Wraps `problem` with synthetic `read` entry count.
        pub fn new(problem: problem::MipProblem, read: u64) -> Lowered {
            Lowered { problem, read }
        }
    }

    impl method::Emitted for Lowered {
        fn problem(&self) -> &problem::MipProblem {
            &self.problem
        }

        fn read(&self) -> u64 {
            self.read
        }
    }
}

pub mod rng {
    //! Deterministic SplitMix64 pseudorandom number generator for seeded test suites.
    //!
    //! Reference: Guy L. Steele Jr., Doug Lea, and Christine H. Flood (2014). Fast splittable
    //! pseudorandom number generators. Proceedings of the 2014 ACM International Conference on
    //! Object Oriented Programming Systems Languages & Applications (OOPSLA '14), 453–472.

    /// Seeded SplitMix64 generator producing reproducible integer, uniform float, and shuffled
    /// sequences across platforms.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Rng(u64);

    impl Rng {
        /// Seeds a SplitMix64 stream from `(seed, salt)`.
        pub fn new(seed: u64, salt: u64) -> Rng {
            Rng(seed.wrapping_mul(0xA24B_AED4_963E_E407) ^ salt.wrapping_mul(0x9FB2_1C65_1E98_DF25))
        }

        /// Advances the state and returns the next 64-bit output word.
        #[expect(
            clippy::should_implement_trait,
            reason = "infallible u64 PRNG step method used across deterministic test generators"
        )]
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// Draws a double-precision float uniformly in `[0.0, 1.0)`.
        pub fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1_u64 << 53) as f64
        }

        /// Draws an integer in the inclusive range `lo..=hi`.
        pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
            lo + self.next() % (hi - lo + 1)
        }

        /// Draws a double-precision float uniformly in `[lo, hi)`.
        pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }

        /// Returns `items` permuted by an in-place Fisher–Yates shuffle.
        pub fn shuffle<T>(&mut self, items: Vec<T>) -> Vec<T> {
            (1..items.len()).rev().fold(items, |mut items, i| {
                let j = self.range(0, i as u64) as usize;
                items.swap(i, j);
                items
            })
        }
    }
}
