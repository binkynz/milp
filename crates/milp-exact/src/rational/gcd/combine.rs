//! Multi-limb fused multiply-add/sub kernels for Lehmer GCD and rational reconstruction.

const LEHMER_COFACTOR_LIMIT_U64: u64 = 1_u64 << 62;
const LEHMER_PAIR_LIMIT_U64: u64 = 1_u64 << 63;
const LOW_64_MASK: u128 = 0xffff_ffff_ffff_ffff;

#[inline]
pub(super) fn compose_lehmer(
    m1: super::LehmerMatrix,
    m2: super::LehmerMatrix,
) -> Option<super::LehmerMatrix> {
    let a =
        m2.a.checked_mul(m1.a)?
            .checked_add(m2.b.checked_mul(m1.c)?)?;
    let b =
        m2.a.checked_mul(m1.b)?
            .checked_add(m2.b.checked_mul(m1.d)?)?;
    let c =
        m2.c.checked_mul(m1.a)?
            .checked_add(m2.d.checked_mul(m1.c)?)?;
    let d =
        m2.c.checked_mul(m1.b)?
            .checked_add(m2.d.checked_mul(m1.d)?)?;
    if (a | b | c | d) >= LEHMER_PAIR_LIMIT_U64 {
        return None;
    }
    Some(super::LehmerMatrix {
        a,
        b,
        c,
        d,
        even: m1.even == m2.even,
    })
}

struct WideArgs<'a> {
    x_lo: &'a [u64],
    x_hi: &'a [u64],
    y_lo: &'a [u64],
    y_hi: &'a [u64],
    kx: u128,
    ky: u128,
    common: usize,
    n: usize,
}

#[inline]
fn trim_len_slice(limbs: &[u64]) -> usize {
    limbs.iter().rposition(|&w| w != 0).map_or(0, |i| i + 1)
}

pub(crate) fn fused_add_mul_limbs(x: &[u64], kx: u64, y: &[u64], ky: u64, out: &mut Vec<u64>) {
    let common = x.len().min(y.len());
    let n = x.len().max(y.len());
    let cap = n.saturating_add(2);
    if out.len() < cap {
        out.resize(cap, 0);
    }
    let kx_u128 = u128::from(kx);
    let ky_u128 = u128::from(ky);
    let (x_lo, x_hi) = x.split_at_checked(common).unwrap_or((x, &[]));
    let (y_lo, y_hi) = y.split_at_checked(common).unwrap_or((y, &[]));
    let written = if (kx | ky) < LEHMER_COFACTOR_LIMIT_U64 {
        let mut carry = 0_u128;
        let (out_lo, out_rest) = out
            .split_at_mut_checked(common)
            .unwrap_or((&mut [], &mut []));
        for ((&xi, &yi), dst) in x_lo.iter().zip(y_lo).zip(out_lo.iter_mut()) {
            let sum = u128::from(xi) * kx_u128 + u128::from(yi) * ky_u128 + carry;
            *dst = sum as u64;
            carry = sum >> 64;
        }
        let mut pos = common;
        let tail_len = n - common;
        let (out_hi, out_tail) = out_rest
            .split_at_mut_checked(tail_len)
            .unwrap_or((&mut [], &mut []));
        if !x_hi.is_empty() {
            for (&xi, dst) in x_hi.iter().zip(out_hi.iter_mut()) {
                let sum = u128::from(xi) * kx_u128 + carry;
                *dst = sum as u64;
                carry = sum >> 64;
            }
            pos = n;
        } else if !y_hi.is_empty() {
            for (&yi, dst) in y_hi.iter().zip(out_hi.iter_mut()) {
                let sum = u128::from(yi) * ky_u128 + carry;
                *dst = sum as u64;
                carry = sum >> 64;
            }
            pos = n;
        }
        for dst in out_tail.iter_mut() {
            if carry == 0 {
                break;
            }
            *dst = carry as u64;
            carry >>= 64;
            pos += 1;
        }
        pos
    } else {
        let args = WideArgs {
            x_lo,
            x_hi,
            y_lo,
            y_hi,
            kx: kx_u128,
            ky: ky_u128,
            common,
            n,
        };
        fused_add_mul_wide(&args, out)
    };
    out.truncate(written);
    super::trim_limbs(out);
}

fn fused_add_mul_wide(args: &WideArgs<'_>, out: &mut [u64]) -> usize {
    let mut cx = 0_u64;
    let mut cy = 0_u64;
    let mut carry = 0_u128;
    let (out_lo, out_rest) = out
        .split_at_mut_checked(args.common)
        .unwrap_or((&mut [], &mut []));
    for ((&xi, &yi), dst) in args.x_lo.iter().zip(args.y_lo).zip(out_lo.iter_mut()) {
        let px = u128::from(xi) * args.kx + u128::from(cx);
        let lx = px & LOW_64_MASK;
        cx = (px >> 64) as u64;
        let py = u128::from(yi) * args.ky + u128::from(cy);
        let ly = py & LOW_64_MASK;
        cy = (py >> 64) as u64;
        let sum = lx + ly + carry;
        *dst = sum as u64;
        carry = sum >> 64;
    }
    let mut tail_y = u128::from(cy);
    let mut tail_x = u128::from(cx);
    let tail_len = args.n - args.common;
    let (out_hi, out_tail) = out_rest
        .split_at_mut_checked(tail_len)
        .unwrap_or((&mut [], &mut []));
    let mut pos = args.common;
    if !args.x_hi.is_empty() {
        for (&xi, dst) in args.x_hi.iter().zip(out_hi.iter_mut()) {
            let px = u128::from(xi) * args.kx + u128::from(cx);
            let lx = px & LOW_64_MASK;
            cx = (px >> 64) as u64;
            let sum = lx + tail_y + carry;
            tail_y = 0;
            *dst = sum as u64;
            carry = sum >> 64;
        }
        tail_x = u128::from(cx);
        pos = args.n;
    } else if !args.y_hi.is_empty() {
        for (&yi, dst) in args.y_hi.iter().zip(out_hi.iter_mut()) {
            let py = u128::from(yi) * args.ky + u128::from(cy);
            let ly = py & LOW_64_MASK;
            cy = (py >> 64) as u64;
            let sum = tail_x + ly + carry;
            tail_x = 0;
            *dst = sum as u64;
            carry = sum >> 64;
        }
        tail_y = u128::from(cy);
        pos = args.n;
    }
    let mut tail = tail_x + tail_y + carry;
    for dst in out_tail.iter_mut() {
        if tail == 0 {
            break;
        }
        *dst = tail as u64;
        tail >>= 64;
        pos += 1;
    }
    pos
}

pub(crate) fn fused_sub_mul_limbs(x: &[u64], kx: u64, y: &[u64], ky: u64, out: &mut Vec<u64>) {
    let common = x.len().min(y.len());
    let n = x.len().max(y.len());
    let cap = n.saturating_add(1);
    if out.len() < cap {
        out.resize(cap, 0);
    }
    let kx_u128 = u128::from(kx);
    let ky_u128 = u128::from(ky);
    let (x_lo, x_hi) = x.split_at_checked(common).unwrap_or((x, &[]));
    let (y_lo, y_hi) = y.split_at_checked(common).unwrap_or((y, &[]));
    let written = if (kx | ky) < LEHMER_COFACTOR_LIMIT_U64 {
        let mut carry = 0_i128;
        let (out_lo, out_rest) = out
            .split_at_mut_checked(common)
            .unwrap_or((&mut [], &mut []));
        for ((&xi, &yi), dst) in x_lo.iter().zip(y_lo).zip(out_lo.iter_mut()) {
            let acc =
                (u128::from(xi) * kx_u128) as i128 - (u128::from(yi) * ky_u128) as i128 + carry;
            *dst = acc as u64;
            carry = acc >> 64;
        }
        let tail_len = n - common;
        let (out_hi, out_tail) = out_rest
            .split_at_mut_checked(tail_len)
            .unwrap_or((&mut [], &mut []));
        let mut pos = common;
        if !x_hi.is_empty() {
            for (&xi, dst) in x_hi.iter().zip(out_hi.iter_mut()) {
                let acc = (u128::from(xi) * kx_u128) as i128 + carry;
                *dst = acc as u64;
                carry = acc >> 64;
            }
            pos = n;
        } else if !y_hi.is_empty() {
            for (&yi, dst) in y_hi.iter().zip(out_hi.iter_mut()) {
                let acc = -((u128::from(yi) * ky_u128) as i128) + carry;
                *dst = acc as u64;
                carry = acc >> 64;
            }
            pos = n;
        }
        debug_assert!(carry >= 0 && (carry >> 64) == 0);
        if carry > 0
            && let Some(slot) = out_tail.first_mut()
        {
            *slot = carry as u64;
            pos += 1;
        }
        pos
    } else {
        let args = WideArgs {
            x_lo,
            x_hi,
            y_lo,
            y_hi,
            kx: kx_u128,
            ky: ky_u128,
            common,
            n,
        };
        fused_sub_mul_wide(&args, out)
    };
    out.truncate(written);
    super::trim_limbs(out);
}

fn fused_sub_mul_wide(args: &WideArgs<'_>, out: &mut [u64]) -> usize {
    let mut cx = 0_u64;
    let mut cy = 0_u64;
    let mut borrow = 0_u64;
    let (out_lo, out_rest) = out
        .split_at_mut_checked(args.common)
        .unwrap_or((&mut [], &mut []));
    for ((&xi, &yi), dst) in args.x_lo.iter().zip(args.y_lo).zip(out_lo.iter_mut()) {
        let px = u128::from(xi) * args.kx + u128::from(cx);
        let lx = px as u64;
        cx = (px >> 64) as u64;
        let py = u128::from(yi) * args.ky + u128::from(cy);
        let ly = py as u64;
        cy = (py >> 64) as u64;
        let (d1, b1) = lx.overflowing_sub(ly);
        let (d2, b2) = d1.overflowing_sub(borrow);
        borrow = u64::from(b1) | u64::from(b2);
        *dst = d2;
    }
    let mut tail_y = cy;
    let mut tail_x = cx;
    let tail_len = args.n - args.common;
    let (out_hi, out_tail) = out_rest
        .split_at_mut_checked(tail_len)
        .unwrap_or((&mut [], &mut []));
    let mut pos = args.common;
    if !args.x_hi.is_empty() {
        for (&xi, dst) in args.x_hi.iter().zip(out_hi.iter_mut()) {
            let px = u128::from(xi) * args.kx + u128::from(cx);
            let lx = px as u64;
            cx = (px >> 64) as u64;
            let (d1, b1) = lx.overflowing_sub(tail_y);
            tail_y = 0;
            let (d2, b2) = d1.overflowing_sub(borrow);
            borrow = u64::from(b1) | u64::from(b2);
            *dst = d2;
        }
        tail_x = cx;
        pos = args.n;
    } else if !args.y_hi.is_empty() {
        for (&yi, dst) in args.y_hi.iter().zip(out_hi.iter_mut()) {
            let py = u128::from(yi) * args.ky + u128::from(cy);
            let ly = py as u64;
            cy = (py >> 64) as u64;
            let (d1, b1) = tail_x.overflowing_sub(ly);
            tail_x = 0;
            let (d2, b2) = d1.overflowing_sub(borrow);
            borrow = u64::from(b1) | u64::from(b2);
            *dst = d2;
        }
        tail_y = cy;
        pos = args.n;
    }
    let tail = u128::from(tail_y) + u128::from(borrow);
    debug_assert!(u128::from(tail_x) >= tail);
    if u128::from(tail_x) > tail
        && let Some(slot) = out_tail.first_mut()
    {
        *slot = (u128::from(tail_x) - tail) as u64;
        pos += 1;
    }
    pos
}

/// Writes the low words of `x * kx - y * ky` over the common length into `out`, returning the
/// signed high carry.
///
/// Requires `x.len() == y.len() == out.len()` and `kx, ky < 2^63`. Keeping one row per loop lets
/// both coefficients and all slice pointers stay in registers without spilling; unrolling by four
/// hides multiply latency and keeps loop control overhead negligible.
#[inline(never)]
fn sub_mul_row(x: &[u64], y: &[u64], kx: u64, ky: u64, out: &mut [u64]) -> i64 {
    debug_assert_eq!(x.len(), y.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len().min(y.len()).min(out.len());
    let (Some(x), Some(y), Some(out)) = (x.get(..n), y.get(..n), out.get_mut(..n)) else {
        return 0;
    };
    let kx_u = u128::from(kx);
    let ky_u = u128::from(ky);
    let mut carry = 0_i64;
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    let (y_chunks, y_rem) = y.as_chunks::<4>();
    let (out_chunks, out_rem) = out.as_chunks_mut::<4>();
    for ((&[x0, x1, x2, x3], &[y0, y1, y2, y3]), [o0, o1, o2, o3]) in
        x_chunks.iter().zip(y_chunks).zip(out_chunks.iter_mut())
    {
        let d0 = (u128::from(x0) * kx_u) as i128 - (u128::from(y0) * ky_u) as i128;
        let d1 = (u128::from(x1) * kx_u) as i128 - (u128::from(y1) * ky_u) as i128;
        let d2 = (u128::from(x2) * kx_u) as i128 - (u128::from(y2) * ky_u) as i128;
        let d3 = (u128::from(x3) * kx_u) as i128 - (u128::from(y3) * ky_u) as i128;
        let a0 = d0 + i128::from(carry);
        *o0 = a0 as u64;
        let a1 = d1 + i128::from((a0 >> 64) as i64);
        *o1 = a1 as u64;
        let a2 = d2 + i128::from((a1 >> 64) as i64);
        *o2 = a2 as u64;
        let a3 = d3 + i128::from((a2 >> 64) as i64);
        *o3 = a3 as u64;
        carry = (a3 >> 64) as i64;
    }
    for ((&xi, &yi), dst) in x_rem.iter().zip(y_rem).zip(out_rem.iter_mut()) {
        let acc =
            (u128::from(xi) * kx_u) as i128 - (u128::from(yi) * ky_u) as i128 + i128::from(carry);
        *dst = acc as u64;
        carry = (acc >> 64) as i64;
    }
    carry
}

/// Writes the low words of `x * k[0] - y * k[1]` and `y * k[2] - x * k[3]` over the common length
/// into `out_x` and `out_y`, returning both signed carries.
#[inline]
fn cross_rows(
    x: &[u64],
    y: &[u64],
    k: [u64; 4],
    out_x: &mut [u64],
    out_y: &mut [u64],
) -> (i64, i64) {
    let [k0, k1, k2, k3] = k;
    let cx = sub_mul_row(x, y, k0, k1, out_x);
    let cy = sub_mul_row(y, x, k2, k3, out_y);
    (cx, cy)
}

/// Writes both rows of `m` applied to `(a, b)` into `na` and `nb` as magnitudes, returning their
/// trimmed limb lengths. Requires cofactors below `2^63`.
#[inline(never)]
pub(super) fn lehmer_combine_pair(
    a: &[u64],
    b: &[u64],
    m: super::LehmerMatrix,
    na: &mut Vec<u64>,
    nb: &mut Vec<u64>,
) -> (usize, usize) {
    debug_assert!((m.a | m.b | m.c | m.d) < LEHMER_PAIR_LIMIT_U64);
    let common = a.len().min(b.len());
    let n = a.len().max(b.len());
    let cap = n.saturating_add(1);
    if na.len() < cap {
        na.resize(cap, 0);
    }
    if nb.len() < cap {
        nb.resize(cap, 0);
    }
    let ca_u = u128::from(m.a);
    let cb_u = u128::from(m.b);
    let cc_u = u128::from(m.c);
    let cd_u = u128::from(m.d);
    let (a_lo, a_hi) = a.split_at_checked(common).unwrap_or((a, &[]));
    let (b_lo, b_hi) = b.split_at_checked(common).unwrap_or((b, &[]));
    let (na_lo, na_rest) = na
        .split_at_mut_checked(common)
        .unwrap_or((&mut [], &mut []));
    let (nb_lo, nb_rest) = nb
        .split_at_mut_checked(common)
        .unwrap_or((&mut [], &mut []));
    let tail_len = n - common;
    let na_hi = na_rest.get_mut(..tail_len).unwrap_or(&mut []);
    let nb_hi = nb_rest.get_mut(..tail_len).unwrap_or(&mut []);
    let (mut carry_a, mut carry_b);
    if m.even {
        (carry_a, carry_b) = cross_rows(a_lo, b_lo, [m.a, m.b, m.d, m.c], na_lo, nb_lo);
        if !a_hi.is_empty() {
            for ((&ai, da), db) in a_hi.iter().zip(na_hi.iter_mut()).zip(nb_hi.iter_mut()) {
                let a_u = u128::from(ai);
                let acc_a = (a_u * ca_u) as i128 + i128::from(carry_a);
                let acc_b = -((a_u * cc_u) as i128) + i128::from(carry_b);
                *da = acc_a as u64;
                *db = acc_b as u64;
                carry_a = (acc_a >> 64) as i64;
                carry_b = (acc_b >> 64) as i64;
            }
        } else if !b_hi.is_empty() {
            for ((&bi, da), db) in b_hi.iter().zip(na_hi.iter_mut()).zip(nb_hi.iter_mut()) {
                let b_u = u128::from(bi);
                let acc_a = -((b_u * cb_u) as i128) + i128::from(carry_a);
                let acc_b = (b_u * cd_u) as i128 + i128::from(carry_b);
                *da = acc_a as u64;
                *db = acc_b as u64;
                carry_a = (acc_a >> 64) as i64;
                carry_b = (acc_b >> 64) as i64;
            }
        }
    } else {
        (carry_a, carry_b) = cross_rows(b_lo, a_lo, [m.b, m.a, m.c, m.d], na_lo, nb_lo);
        if !a_hi.is_empty() {
            for ((&ai, da), db) in a_hi.iter().zip(na_hi.iter_mut()).zip(nb_hi.iter_mut()) {
                let a_u = u128::from(ai);
                let acc_a = -((a_u * ca_u) as i128) + i128::from(carry_a);
                let acc_b = (a_u * cc_u) as i128 + i128::from(carry_b);
                *da = acc_a as u64;
                *db = acc_b as u64;
                carry_a = (acc_a >> 64) as i64;
                carry_b = (acc_b >> 64) as i64;
            }
        } else if !b_hi.is_empty() {
            for ((&bi, da), db) in b_hi.iter().zip(na_hi.iter_mut()).zip(nb_hi.iter_mut()) {
                let b_u = u128::from(bi);
                let acc_a = (b_u * cb_u) as i128 + i128::from(carry_a);
                let acc_b = -((b_u * cd_u) as i128) + i128::from(carry_b);
                *da = acc_a as u64;
                *db = acc_b as u64;
                carry_a = (acc_a >> 64) as i64;
                carry_b = (acc_b >> 64) as i64;
            }
        }
    }
    (
        finish_abs_row(na, n, carry_a),
        finish_abs_row(nb, n, carry_b),
    )
}

/// Completes a combined row whose low `n` limbs are in `out` and whose signed high word is `top`,
/// replacing a negative value by its magnitude, and returns the trimmed limb length.
///
/// Callers apply unimodular matrices, so `|row|` keeps the GCD; certified matrices never yield a
/// negative row, while half-word-rule matrices may overshoot by one quotient.
#[inline]
fn finish_abs_row(out: &mut [u64], n: usize, top: i64) -> usize {
    let high = if top < 0 {
        let mut carry = true;
        for w in out.iter_mut().take(n) {
            let (nw, c) = (!*w).overflowing_add(u64::from(carry));
            *w = nw;
            carry = c;
        }
        (!(top as u64)).wrapping_add(u64::from(carry))
    } else {
        top as u64
    };
    let mut len = n;
    if high != 0
        && let Some(slot) = out.get_mut(n)
    {
        *slot = high;
        len += 1;
    }
    trim_len_slice(out.get(..len).unwrap_or(&[]))
}
