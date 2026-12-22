//! Multi-limb fused multiply-add/sub kernels for Lehmer GCD and rational reconstruction.

const LEHMER_COFACTOR_LIMIT_U64: u64 = 1_u64 << 62;
const LEHMER_PAIR_LIMIT_U64: u64 = 1_u64 << 63;
const LOW_64_MASK: u128 = 0xffff_ffff_ffff_ffff;

#[inline]
pub(super) fn sub_mul_u128_u64(x: u128, kx: u64, y: u128, ky: u64) -> u128 {
    let kx_u = u128::from(kx);
    let ky_u = u128::from(ky);
    let low = (u128::from(x as u64) * kx_u) as i128 - (u128::from(y as u64) * ky_u) as i128;
    let r0 = low as u64;
    let carry = low >> 64;
    let high = (u128::from((x >> 64) as u64) * kx_u) as i128
        - (u128::from((y >> 64) as u64) * ky_u) as i128
        + carry;
    debug_assert!((high >> 64) == 0);
    u128::from(r0) | (u128::from(high as u64) << 64)
}

#[inline]
fn lehmer_quot_u64(
    u: u64,
    v: u64,
    u_lo: u64,
    v_hi: u64,
    u_hi: u64,
    v_lo: u64,
) -> Option<(u64, u64)> {
    if u_lo < v_hi {
        return None;
    }
    let u_hi_1 = u_hi - v_lo;
    if u_hi_1 < v_lo {
        return Some((1, u - v));
    }
    let u_lo_1 = u_lo - v_hi;
    if u_lo_1 < v_hi {
        return None;
    }
    let u_hi_2 = u_hi_1 - v_lo;
    if u_hi_2 < v_lo {
        return Some((2, u - (v << 1)));
    }
    let u_lo_2 = u_lo_1 - v_hi;
    if u_lo_2 < v_hi {
        return None;
    }
    let u_hi_3 = u_hi_2 - v_lo;
    if u_hi_3 < v_lo {
        return Some((3, u - v - (v << 1)));
    }
    let q = u_lo / v_hi;
    if q == 0 {
        return None;
    }
    let pv = q.checked_mul(v_lo)?;
    if pv > u_hi || u_hi - pv >= v_lo {
        return None;
    }
    Some((q, u - q * v))
}

#[inline]
fn lehmer_advance_u64(
    a0: u64,
    b0: u64,
    a1: u64,
    b1: u64,
    q: u64,
    limit: u64,
) -> Option<(u64, u64)> {
    let (na, nb) = if q <= 3 {
        // `a0, b0, a1, b1 < 2^31`, so `a0 + 3 * a1 < 2^33` cannot overflow `u64`.
        (a0 + q * a1, b0 + q * b1)
    } else {
        (
            a0.saturating_add(q.saturating_mul(a1)),
            b0.saturating_add(q.saturating_mul(b1)),
        )
    };
    (na < limit && nb < limit).then_some((na, nb))
}

#[inline]
pub(super) fn lehmer_u64_stage(
    mut u: u64,
    mut v: u64,
    limit: u64,
    symmetric_err: bool,
) -> Option<super::LehmerMatrix> {
    if v == 0 {
        return None;
    }
    let (mut a0, mut b0, mut a1, mut b1) = (1_u64, 0_u64, 0_u64, 1_u64);
    let mut steps = 0_u32;

    if symmetric_err {
        loop {
            let e = (a0 + b0) << 1;
            let f = (a1 + b1) << 1;
            if u < e || v <= f {
                break;
            }
            let Some((q, nu)) = lehmer_quot_u64(u, v, u - e, v + f, u + e, v - f) else {
                break;
            };
            let Some((na, nb)) = lehmer_advance_u64(a0, b0, a1, b1, q, limit) else {
                break;
            };
            a0 = a1;
            b0 = b1;
            a1 = na;
            b1 = nb;
            u = v;
            v = nu;
            steps += 1;
        }
    } else {
        // Unroll one even/odd pair per iteration to eliminate parity branches.
        loop {
            // Even step: `u_true in [u - b0, u + a0]`, `v_true in [v - a1, v + b1]`.
            if u < b0 || v <= a1 {
                break;
            }
            let Some((q, nu)) = lehmer_quot_u64(u, v, u - b0, v + b1, u + a0, v - a1) else {
                break;
            };
            let Some((na, nb)) = lehmer_advance_u64(a0, b0, a1, b1, q, limit) else {
                break;
            };
            a0 = a1;
            b0 = b1;
            a1 = na;
            b1 = nb;
            u = v;
            v = nu;
            steps += 1;

            // Odd step: `u_true in [u - a0, u + b0]`, `v_true in [v - b1, v + a1]`.
            if u < a0 || v <= b1 {
                break;
            }
            let Some((q, nu)) = lehmer_quot_u64(u, v, u - a0, v + a1, u + b0, v - b1) else {
                break;
            };
            let Some((na, nb)) = lehmer_advance_u64(a0, b0, a1, b1, q, limit) else {
                break;
            };
            a0 = a1;
            b0 = b1;
            a1 = na;
            b1 = nb;
            u = v;
            v = nu;
            steps += 1;
        }
    }

    (steps > 0).then_some(super::LehmerMatrix {
        a: a0,
        b: b0,
        c: a1,
        d: b1,
        even: (steps & 1) == 0,
    })
}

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

#[inline]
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
    let (na_hi, na_tail) = na_rest
        .split_at_mut_checked(tail_len)
        .unwrap_or((&mut [], &mut []));
    let (nb_hi, nb_tail) = nb_rest
        .split_at_mut_checked(tail_len)
        .unwrap_or((&mut [], &mut []));
    let mut carry_a = 0_i64;
    let mut carry_b = 0_i64;
    if m.even {
        for (((&ai, &bi), da), db) in a_lo
            .iter()
            .zip(b_lo)
            .zip(na_lo.iter_mut())
            .zip(nb_lo.iter_mut())
        {
            let a_u = u128::from(ai);
            let b_u = u128::from(bi);
            let acc_a = (a_u * ca_u) as i128 - (b_u * cb_u) as i128 + i128::from(carry_a);
            let acc_b = (b_u * cd_u) as i128 - (a_u * cc_u) as i128 + i128::from(carry_b);
            *da = acc_a as u64;
            *db = acc_b as u64;
            carry_a = (acc_a >> 64) as i64;
            carry_b = (acc_b >> 64) as i64;
        }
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
        for (((&ai, &bi), da), db) in a_lo
            .iter()
            .zip(b_lo)
            .zip(na_lo.iter_mut())
            .zip(nb_lo.iter_mut())
        {
            let a_u = u128::from(ai);
            let b_u = u128::from(bi);
            let acc_a = (b_u * cb_u) as i128 - (a_u * ca_u) as i128 + i128::from(carry_a);
            let acc_b = (a_u * cc_u) as i128 - (b_u * cd_u) as i128 + i128::from(carry_b);
            *da = acc_a as u64;
            *db = acc_b as u64;
            carry_a = (acc_a >> 64) as i64;
            carry_b = (acc_b >> 64) as i64;
        }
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
    debug_assert!(carry_a >= 0 && carry_b >= 0);
    let mut len_a = n;
    if carry_a > 0
        && let Some(slot) = na_tail.first_mut()
    {
        *slot = carry_a as u64;
        len_a += 1;
    }
    let mut len_b = n;
    if carry_b > 0
        && let Some(slot) = nb_tail.first_mut()
    {
        *slot = carry_b as u64;
        len_b += 1;
    }
    (
        trim_len_slice(na.get(..len_a).unwrap_or(&[])),
        trim_len_slice(nb.get(..len_b).unwrap_or(&[])),
    )
}
