//! Fixed-point grid classification and bound-window fitting for [`super::Vertex`].

use milp_exact::wide;

impl super::Vertex {
    #[inline]
    pub(super) fn fits_interval(
        (lower, upper): (i64, i64),
        sides: super::BoundSides,
        exponent: i32,
        interval: super::Interval,
    ) -> super::Fit {
        if let Some(fit) = super::Vertex::near_sides(interval, (lower, upper), sides, exponent) {
            return fit;
        }
        if sides == super::BoundSides::Both {
            return super::Vertex::far(interval, (lower, upper), exponent);
        }
        super::Vertex::far_sides(interval, (lower, upper), sides, exponent)
    }

    #[inline]
    pub(super) fn fits_whole_direct(
        sides: super::BoundSides,
        lower: i64,
        upper: i64,
        exponent: i32,
        whole: i128,
    ) -> super::Fit {
        if sides == super::BoundSides::None {
            return super::Fit::Within;
        }
        if super::Vertex::GRID == 128 {
            if (-128..0).contains(&exponent) {
                let low_ok = !matches!(
                    sides,
                    super::BoundSides::Both | super::BoundSides::LowerOnly
                ) || whole >= i128::from(lower);
                let high_ok = !matches!(
                    sides,
                    super::BoundSides::Both | super::BoundSides::UpperOnly
                ) || whole <= i128::from(upper);
                return if low_ok && high_ok {
                    super::Fit::Within
                } else {
                    super::Fit::Outside
                };
            }
            if (0..=125).contains(&exponent)
                && let Ok(shift) = u32::try_from(exponent)
            {
                let tol = 1_i128 << shift;
                let low_ok = !matches!(
                    sides,
                    super::BoundSides::Both | super::BoundSides::LowerOnly
                ) || whole >= i128::from(lower) - tol;
                let high_ok = !matches!(
                    sides,
                    super::BoundSides::Both | super::BoundSides::UpperOnly
                ) || whole <= i128::from(upper) + tol;
                return if low_ok && high_ok {
                    super::Fit::Within
                } else {
                    super::Fit::Outside
                };
            }
        }
        let w = wide::Wide::from_i128_shl128(whole);
        super::Vertex::fits_interval(
            (lower, upper),
            sides,
            exponent,
            super::Interval { lower: w, upper: w },
        )
    }

    pub(super) fn far_sides(
        interval: super::Interval,
        (lower, upper): (i64, i64),
        sides: super::BoundSides,
        exponent: i32,
    ) -> super::Fit {
        let Some(tolerance) = super::Vertex::point(1, exponent) else {
            return super::Fit::Outside;
        };
        if matches!(
            sides,
            super::BoundSides::Both | super::BoundSides::LowerOnly
        ) {
            let Some(floor) =
                super::Vertex::point(lower, 0).and_then(|bound| bound.checked_sub(tolerance))
            else {
                return super::Fit::Outside;
            };
            if interval.lower < floor {
                return super::Fit::Outside;
            }
        }
        if matches!(
            sides,
            super::BoundSides::Both | super::BoundSides::UpperOnly
        ) {
            let Some(ceiling) =
                super::Vertex::point(upper, 0).and_then(|bound| bound.checked_add(tolerance))
            else {
                return super::Fit::Outside;
            };
            if interval.upper > ceiling {
                return super::Fit::Outside;
            }
        }
        super::Fit::Within
    }

    // The fit read on whole parts and fractions in i128, where both ends' whole parts fit and
    // the tolerance lies within `[-128, 125]`: the exact same comparison as `far` / `far_sides`,
    // without building the grid endpoints in 384 bits.
    #[inline]
    pub(super) fn near_sides(
        interval: super::Interval,
        (lower, upper): (i64, i64),
        sides: super::BoundSides,
        exponent: i32,
    ) -> Option<super::Fit> {
        if super::Vertex::GRID != 128 || sides == super::BoundSides::None {
            return None;
        }
        let low = interval.lower.split()?;
        let high = interval.upper.split()?;
        super::Vertex::fits_split_bounds(low, high, (lower, upper), sides, exponent)
    }

    #[inline]
    fn fits_split_bounds(
        low: (i128, u128),
        high: (i128, u128),
        (lower, upper): (i64, i64),
        sides: super::BoundSides,
        exponent: i32,
    ) -> Option<super::Fit> {
        if super::Vertex::GRID != 128 || sides == super::BoundSides::None {
            return None;
        }
        let check_low = matches!(
            sides,
            super::BoundSides::Both | super::BoundSides::LowerOnly
        );
        let check_high = matches!(
            sides,
            super::BoundSides::Both | super::BoundSides::UpperOnly
        );
        if (-128..0).contains(&exponent) {
            let shift = u32::try_from(super::Vertex::GRID.checked_add(exponent)?).ok()?;
            let step = 1_u128.checked_shl(shift)?;
            let low_ok = !check_low || {
                let floor = (i128::from(lower) - 1, 0_u128.wrapping_sub(step));
                low >= floor
            };
            let high_ok = !check_high || {
                let ceiling = (i128::from(upper), step);
                high <= ceiling
            };
            return Some(if low_ok && high_ok {
                super::Fit::Within
            } else {
                super::Fit::Outside
            });
        }
        if (0..=125).contains(&exponent) {
            let shift = u32::try_from(exponent).ok()?;
            let tol = 1_i128 << shift;
            let low_ok = !check_low || {
                let floor = (i128::from(lower) - tol, 0_u128);
                low >= floor
            };
            let high_ok = !check_high || {
                let ceiling = (i128::from(upper) + tol, 0_u128);
                high <= ceiling
            };
            return Some(if low_ok && high_ok {
                super::Fit::Within
            } else {
                super::Fit::Outside
            });
        }
        None
    }

    #[inline]
    pub(super) fn fits_split(
        bounds: (i64, i64),
        sides: super::BoundSides,
        exponent: i32,
        whole: i128,
        frac: u128,
    ) -> super::Fit {
        if sides == super::BoundSides::None {
            return super::Fit::Within;
        }
        let point = (whole, frac);
        if let Some(fit) = super::Vertex::fits_split_bounds(point, point, bounds, sides, exponent) {
            return fit;
        }
        let w = wide::Wide::from_split(whole, frac);
        if sides == super::BoundSides::Both {
            return super::Vertex::far(super::Interval { lower: w, upper: w }, bounds, exponent);
        }
        super::Vertex::far_sides(
            super::Interval { lower: w, upper: w },
            bounds,
            sides,
            exponent,
        )
    }

    // The fit with both ends built on the grid.
    pub(super) fn far(
        interval: super::Interval,
        (lower, upper): (i64, i64),
        exponent: i32,
    ) -> super::Fit {
        let ends = super::Vertex::point(1, exponent).and_then(|tolerance| {
            super::Vertex::point(lower, 0)
                .and_then(|lower| lower.checked_sub(tolerance))
                .zip(super::Vertex::point(upper, 0).and_then(|upper| upper.checked_add(tolerance)))
        });

        match ends {
            Some((floor, ceiling)) if interval.lower >= floor && interval.upper <= ceiling => {
                super::Fit::Within
            }
            _ => super::Fit::Outside,
        }
    }

    // value·2^exponent on the grid.
    pub(super) fn point(value: i64, exponent: i32) -> Option<wide::Wide> {
        let shift = u32::try_from(super::Vertex::GRID.checked_add(exponent)?).ok()?;

        wide::Wide::from_i128(i128::from(value)).checked_shl(shift)
    }

    // A finite f64 on the grid, classified as an exact `DyadicPoint` when no bits fall below
    // 2^-GRID or as a rounded `[lower, upper]` grid interval otherwise; None if not finite or out
    // of the 384-bit grid range.
    pub(super) fn grid_classified(value: f64) -> Option<super::ClassifiedGrid> {
        if !value.is_finite() {
            return None;
        }
        let bits = value.to_bits();
        let biased = i32::try_from((bits >> 52) & 0x7ff).ok()?;
        let fraction = bits & ((1 << 52) - 1);
        // Zero, of either sign, is most of a vertex's values: it is on the grid as it stands.
        if biased == 0 && fraction == 0 {
            return Some(super::ClassifiedGrid::Split {
                point: super::DyadicPoint {
                    mantissa: 0,
                    shift: 0,
                    negative: false,
                },
                whole: 0,
                frac: 0,
            });
        }
        let (mantissa, exponent) = match biased {
            0 => (fraction, -1074),
            _ => (fraction | (1 << 52), biased - 1075),
        };
        let shift = exponent.checked_add(super::Vertex::GRID)?;
        let negative = value.is_sign_negative();
        match u32::try_from(shift) {
            Ok(left) if left < 128 => {
                let mag = u128::from(mantissa);
                let f = mag << left;
                let w = if left == 0 {
                    0_u128
                } else {
                    mag >> (128 - left)
                };
                let (whole, frac) = if negative {
                    let (nf, borrow) = 0_u128.overflowing_sub(f);
                    (-(w as i128) - i128::from(borrow), nf)
                } else {
                    (w as i128, f)
                };
                let shift_u16 = u16::try_from(left).ok()?;
                Some(super::ClassifiedGrid::Split {
                    point: super::DyadicPoint {
                        mantissa,
                        shift: shift_u16,
                        negative,
                    },
                    whole,
                    frac,
                })
            }
            Ok(left) => {
                let exact = wide::Wide::from_u64_shl_signed(mantissa, left, negative)?;
                let shift_u16 = u16::try_from(left).ok()?;
                Some(super::ClassifiedGrid::Exact {
                    interval: super::Interval {
                        lower: exact,
                        upper: exact,
                    },
                    point: super::DyadicPoint {
                        mantissa,
                        shift: shift_u16,
                        negative,
                    },
                })
            }
            Err(_) => {
                let right = shift.unsigned_abs();
                if right <= mantissa.trailing_zeros() {
                    let shrunk = mantissa >> right;
                    let f = u128::from(shrunk);
                    let (whole, frac) = if negative {
                        let (nf, borrow) = 0_u128.overflowing_sub(f);
                        (-i128::from(borrow), nf)
                    } else {
                        (0_i128, f)
                    };
                    return Some(super::ClassifiedGrid::Split {
                        point: super::DyadicPoint {
                            mantissa: shrunk,
                            shift: 0,
                            negative,
                        },
                        whole,
                        frac,
                    });
                }
                let magnitude = wide::Wide::from_i128(i128::from(mantissa));
                let signed = if negative {
                    magnitude.checked_neg()?
                } else {
                    magnitude
                };
                let lower = signed.floor_shr(right);
                let upper = signed.checked_neg()?.floor_shr(right).checked_neg()?;
                Some(super::ClassifiedGrid::Range(super::Interval {
                    lower,
                    upper,
                }))
            }
        }
    }
}
