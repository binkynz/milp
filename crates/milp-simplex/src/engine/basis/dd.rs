//! Portable IEEE-754 double-double (`Dd`) arithmetic for exact error-free transformations.
//!
//! [`Dd::two_prod`] relies on IEEE-754 [`f64::mul_add`], which uses exact software/libm `fma` when
//! hardware FMA is absent and therefore avoids Veltkamp/Dekker splitting overflow.

/// Portable IEEE-754 double-double number representing `hi + lo`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Dd {
    hi: f64,
    lo: f64,
}

impl Dd {
    pub(super) const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    #[must_use]
    pub(super) const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[must_use]
    pub(super) const fn hi(self) -> f64 {
        self.hi
    }

    #[must_use]
    pub(super) const fn lo(self) -> f64 {
        self.lo
    }

    #[must_use]
    pub(super) fn to_f64(self) -> f64 {
        self.hi() + self.lo()
    }

    #[must_use]
    pub(super) const fn is_finite(self) -> bool {
        self.hi().is_finite() && self.lo().is_finite()
    }

    #[must_use]
    pub(super) fn is_zero(self) -> bool {
        self.hi == 0.0 && self.lo == 0.0
    }

    /// Exact Knuth 6-flop error-free transformation for `a + b`.
    #[must_use]
    pub(super) fn two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let v = s - a;
        Self {
            hi: s,
            lo: (a - (s - v)) + (b - v),
        }
    }

    /// Fast 3-flop error-free transformation for `a + b` when `|a| >= |b|`.
    #[must_use]
    pub(super) fn quick_two_sum(a: f64, b: f64) -> Self {
        let s = a + b;
        Self {
            hi: s,
            lo: b - (s - a),
        }
    }

    /// Exact error-free transformation for `a * b` using IEEE-754 [`f64::mul_add`] (hardware FMA
    /// when available, exact software fallback otherwise).
    #[must_use]
    pub(super) fn two_prod(a: f64, b: f64) -> Self {
        let p = a * b;
        Self {
            hi: p,
            lo: a.mul_add(b, -p),
        }
    }

    #[must_use]
    pub(super) fn add(self, rhs: Self) -> Self {
        let s = Self::two_sum(self.hi, rhs.hi);
        let t = Self::two_sum(self.lo, rhs.lo);
        let v = Self::two_sum(s.hi, s.lo + t.hi);
        Self::two_sum(v.hi, v.lo + t.lo)
    }

    #[must_use]
    pub(super) fn sub(self, rhs: Self) -> Self {
        self.add(Self {
            hi: -rhs.hi,
            lo: -rhs.lo,
        })
    }

    #[must_use]
    pub(super) fn mul_f64(self, rhs: f64) -> Self {
        let p = Self::two_prod(self.hi, rhs);
        Self::quick_two_sum(p.hi, p.lo + self.lo * rhs)
    }
}
