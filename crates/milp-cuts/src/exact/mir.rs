//! Exact integer mixed-integer-rounding (MIR) parameter state.

/// Exact integer MIR rounding multiplier state for divisor `delta > 0` and RHS `b`.
#[derive(Clone, Copy, Debug)]
pub struct MirRounding {
    divisor: i128,
    q0: i128,
    r0: i128,
    rem_comp: i128,
}

impl MirRounding {
    /// Initializes MIR rounding parameters for `(b, divisor)` returning `None` when `divisor <= 0`
    /// or `b` is already an exact multiple of `divisor`.
    #[must_use]
    pub fn new(upper: i128, divisor: i128) -> Option<Self> {
        if divisor <= 0 {
            return None;
        }
        let q0 = upper.div_euclid(divisor);
        let r0 = upper.rem_euclid(divisor);
        if r0 == 0 {
            return None;
        }
        let rem_comp = divisor.checked_sub(r0)?;
        (rem_comp > 0).then_some(Self {
            divisor,
            q0,
            r0,
            rem_comp,
        })
    }

    /// Returns exact MIR rounding multiplier `divisor - r0` (`1` when CG-equivalent).
    #[must_use]
    pub const fn rem_comp(&self) -> i128 {
        self.rem_comp
    }

    /// Returns exact MIR rounded RHS `(divisor - r0) * floor(b / divisor)`.
    #[must_use]
    pub fn rhs(&self) -> Option<i128> {
        self.rem_comp.checked_mul(self.q0)
    }

    /// Rounds an integer shifted variable coefficient `s_coeff * s_j` cleanly in exact arithmetic.
    #[must_use]
    pub fn integer_coeff(&self, s_coeff: i128) -> Option<i128> {
        let qj = s_coeff.div_euclid(self.divisor);
        let rj = s_coeff.rem_euclid(self.divisor);
        let base = self.rem_comp.checked_mul(qj)?;
        if rj > self.r0 {
            base.checked_add(rj.checked_sub(self.r0)?)
        } else {
            Some(base)
        }
    }

    /// Returns the exact scaled MIR coefficient for continuous slack `s >= 0`: `-(-s_coeff).max(0)`.
    /// Positive continuous slacks drop (`0`), negative ones carry `-abs(s_coeff)`.
    #[must_use]
    pub const fn continuous_coeff(&self, s_coeff: i128) -> i128 {
        if s_coeff < 0 { s_coeff } else { 0 }
    }
}
