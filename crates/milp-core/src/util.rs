//! Shared low-level numeric, hashing, and timeout-forwarding primitives.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::{Mul, Neg, Sub};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use std::{io, iter};

use crate::clock;
#[cfg(feature = "bigint")]
use crate::domain;
#[cfg(feature = "bigint")]
use crate::problem::column;

#[cfg(test)]
mod tests;

const FNV1A_64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_64_PRIME: u64 = 0x0000_0100_0000_01b3;
const WATCHDOG_POLL_INTERVAL: Duration = Duration::from_millis(10);
const U64_UPPER_EXCLUSIVE: f64 = (1_u128 << 64) as f64;
const U128_UPPER_EXCLUSIVE: f64 = ((1_u128 << 127) as f64) * 2.0;
const I64_UPPER_EXCLUSIVE: f64 = (1_u128 << 63) as f64;
const I64_LOWER_INCLUSIVE: f64 = i64::MIN as f64;

/// Computes exact mathematical `floor(a / b)`, returning `None` when `b == 0` or on `i128`
/// overflow (`i128::MIN / -1`).
///
/// When `Some(q)` is returned:
/// - for `b > 0`: `q * b <= a < (q + 1) * b`;
/// - for `b < 0`: `q * b >= a > (q + 1) * b`.
#[inline]
#[must_use]
pub const fn floor_div_i128(a: i128, b: i128) -> Option<i128> {
    if b == 0 {
        return None;
    }
    if b == 1 {
        return Some(a);
    }
    if b == -1 {
        return a.checked_neg();
    }
    if a >= i64::MIN as i128
        && a <= i64::MAX as i128
        && b >= i64::MIN as i128
        && b <= i64::MAX as i128
    {
        let n = a as i64;
        let d = b as i64;
        let q = n / d;
        let r = n % d;
        let adj = if r != 0 && ((r < 0) != (d < 0)) { 1 } else { 0 };
        return Some((q - adj) as i128);
    }
    let Some(q) = a.checked_div(b) else {
        return None;
    };
    let Some(r) = a.checked_rem(b) else {
        return None;
    };
    if r != 0 && ((r < 0) != (b < 0)) {
        q.checked_sub(1)
    } else {
        Some(q)
    }
}

/// Computes exact mathematical `ceil(a / b)`, returning `None` when `b == 0` or on `i128`
/// overflow (`i128::MIN / -1`).
///
/// When `Some(q)` is returned:
/// - for `b > 0`: `(q - 1) * b < a <= q * b`;
/// - for `b < 0`: `(q - 1) * b > a >= q * b`.
#[inline]
#[must_use]
pub const fn ceil_div_i128(a: i128, b: i128) -> Option<i128> {
    if b == 0 {
        return None;
    }
    if b == 1 {
        return Some(a);
    }
    if b == -1 {
        return a.checked_neg();
    }
    if a >= i64::MIN as i128
        && a <= i64::MAX as i128
        && b >= i64::MIN as i128
        && b <= i64::MAX as i128
    {
        let n = a as i64;
        let d = b as i64;
        let q = n / d;
        let r = n % d;
        let adj = if r != 0 && ((r > 0) == (d > 0)) { 1 } else { 0 };
        return Some((q + adj) as i128);
    }
    let Some(q) = a.checked_div(b) else {
        return None;
    };
    let Some(r) = a.checked_rem(b) else {
        return None;
    };
    if r != 0 && ((r > 0) == (b > 0)) {
        q.checked_add(1)
    } else {
        Some(q)
    }
}

/// Returns the largest value of `terms` over the bounds of `columns`, or `None` when a needed bound
/// is missing or the activity leaves [`domain::Bounds`] range.
#[cfg(feature = "bigint")]
#[must_use]
pub fn checked_max_activity(
    columns: &[column::Column],
    terms: &[(column::Id, i64)],
) -> Option<i64> {
    let mut max_act: i128 = 0;
    for &(col, coeff) in terms {
        let info = columns.get(col.slot())?;
        let side = if coeff > 0 {
            info.upper()
        } else {
            info.lower()
        };
        let term = i128::from(coeff).checked_mul(i128::from(side.finite()?))?;
        max_act = max_act.checked_add(term)?;
    }

    domain::Bounds::admits(max_act)
        .then(|| i64::try_from(max_act).ok())
        .flatten()
}

/// Sorts `items` by descending `score` under [`f64::total_cmp`], breaking ties by ascending `key`.
pub fn sort_by_score_desc<T, K: Ord>(
    items: &mut [T],
    score: impl Fn(&T) -> f64,
    key: impl Fn(&T) -> K,
) {
    items.sort_by(|a, b| {
        score(b)
            .total_cmp(&score(a))
            .then_with(|| key(a).cmp(&key(b)))
    });
}

/// Yields `(key, scale * target - base)` in ascending key order over the union of both maps, reading
/// a missing entry as zero.
pub fn merge_scaled_deltas<'a, K, V>(
    base: &'a BTreeMap<K, V>,
    target: &'a BTreeMap<K, V>,
    scale: &'a V,
) -> impl Iterator<Item = (K, V)> + 'a
where
    K: Copy + Ord,
    &'a V: Mul<Output = V> + Neg<Output = V>,
    V: Sub<&'a V, Output = V>,
{
    let mut base = base.iter().peekable();
    let mut target = target.iter().peekable();
    iter::from_fn(move || {
        let order = match (base.peek(), target.peek()) {
            (Some((b, _)), Some((t, _))) => b.cmp(t),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => return None,
        };
        match order {
            Ordering::Less => base.next().map(|(&key, b)| (key, -b)),
            Ordering::Greater => target.next().map(|(&key, t)| (key, t * scale)),
            Ordering::Equal => {
                let ((&key, b), (_, t)) = base.next().zip(target.next())?;
                Some((key, t * scale - b))
            }
        }
    })
}

/// Computes the exact integer square root `floor(sqrt(n))` without overflow for all `u64` inputs.
#[must_use]
pub const fn integer_sqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut lo = 1_u64;
    let hi_cap = 1_u64 << 32;
    let mut hi = if n < hi_cap { n } else { hi_cap };
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if mid <= n / mid {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    lo
}

/// Converts `v` to `u64`, mapping `NaN` and negative values to `0` and saturating values at or
/// above `2^64` (including `+inf`) to `u64::MAX`.
#[must_use]
pub const fn f64_to_u64_clamped(v: f64) -> u64 {
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= U64_UPPER_EXCLUSIVE {
        u64::MAX
    } else {
        v as u64
    }
}

/// Converts `v` to `u128`, mapping `NaN` and negative values to `0` and saturating values at or
/// above `2^128` (including `+inf`) to `u128::MAX`.
#[must_use]
pub const fn f64_to_u128_clamped(v: f64) -> u128 {
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= U128_UPPER_EXCLUSIVE {
        u128::MAX
    } else {
        v as u128
    }
}

/// Converts `v` to `i64`, mapping `NaN` to `0` and saturating out-of-range finite or infinite
/// values to `i64::MIN` / `i64::MAX`.
#[must_use]
pub const fn f64_to_i64_clamped(v: f64) -> i64 {
    if v.is_nan() {
        0
    } else if v >= I64_UPPER_EXCLUSIVE {
        i64::MAX
    } else if v <= I64_LOWER_INCLUSIVE {
        i64::MIN
    } else {
        v as i64
    }
}

/// Converts `n` to `u64`, saturating at `u64::MAX` on targets where `usize` is wider.
#[must_use]
pub const fn sat_u64(n: usize) -> u64 {
    let wide = n as u128;
    if wide > u64::MAX as u128 {
        u64::MAX
    } else {
        wide as u64
    }
}

/// Computes `floor(num * 1_000 / den)` for `usize` counts; see [`ratio_per_mille_u64`] for the
/// zero-denominator and saturation behavior.
#[must_use]
pub const fn ratio_per_mille(num: usize, den: usize) -> u32 {
    ratio_per_mille_u64(sat_u64(num), sat_u64(den))
}

/// Computes `floor(num * 1_000 / den)`, returning `0` when `den == 0`.
///
/// The product is formed in `u128`, so it never overflows. The ratio is not clamped to `1_000`:
/// `num > den` yields a value above `1_000`, saturating at `u32::MAX`.
#[must_use]
pub const fn ratio_per_mille_u64(num: u64, den: u64) -> u32 {
    if den == 0 {
        return 0;
    }
    let ratio = (num as u128) * 1_000 / (den as u128);
    if ratio > u32::MAX as u128 {
        u32::MAX
    } else {
        ratio as u32
    }
}

/// Adds `term` to the compensated sum `(sum, comp)` by one Neumaier step.
///
/// The rounding error of `sum + term` accumulates in `comp`; the compensated total is
/// `sum + comp`. The operation order is fixed, so equal inputs give bit-identical results.
#[inline]
pub fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
    let next = *sum + term;
    let delta = if sum.abs() >= term.abs() {
        (*sum - next) + term
    } else {
        (term - next) + *sum
    };
    *comp += delta;
    *sum = next;
}

/// Locks `mutex`, recovering the guarded value if a panicking holder poisoned it.
///
/// Use only where the guarded value stays valid after a panic mid-update.
pub fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Computes the 64-bit FNV-1a hash of `bytes`.
#[must_use]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV1A_64_OFFSET_BASIS, bytes)
}

/// Updates an in-progress 64-bit FNV-1a hash `state` with `bytes`.
#[must_use]
pub const fn fnv1a_64_update(mut state: u64, mut bytes: &[u8]) -> u64 {
    while let Some((&byte, rest)) = bytes.split_first() {
        state ^= byte as u64;
        state = state.wrapping_mul(FNV1A_64_PRIME);
        bytes = rest;
    }

    state
}

struct WatchdogWorker {
    state: Arc<(Mutex<bool>, Condvar)>,
    handle: JoinHandle<()>,
}

/// Cooperative cancellation forwarder combining an optional wall-clock timeout with zero or more
/// external [`clock::CancelToken`]s.
///
/// When `time_limit` is `None` and at most one external token is provided, no OS thread is
/// spawned. Otherwise a named background thread waits on a [`Condvar`] and joins cleanly on drop.
pub struct TimeoutWatchdog {
    token: clock::CancelToken,
    worker: Option<WatchdogWorker>,
}

impl TimeoutWatchdog {
    /// Starts a watchdog forwarding `time_limit` and all `external` tokens into
    /// [`TimeoutWatchdog::token`].
    ///
    /// Propagates [`io::Error`] if OS thread creation fails.
    pub fn spawn(
        time_limit: Option<Duration>,
        external: &[clock::CancelToken],
    ) -> io::Result<TimeoutWatchdog> {
        if time_limit.is_none() {
            let token = match external.first() {
                Some(first) if external.len() == 1 => first.clone(),
                None => clock::CancelToken::new(),
                Some(_) => {
                    return TimeoutWatchdog::spawn_thread(None, external.to_vec());
                }
            };
            return Ok(TimeoutWatchdog {
                token,
                worker: None,
            });
        }

        if time_limit == Some(Duration::ZERO)
            || external.iter().any(clock::CancelToken::is_cancelled)
        {
            let token = clock::CancelToken::new();
            token.cancel();
            return Ok(TimeoutWatchdog {
                token,
                worker: None,
            });
        }

        TimeoutWatchdog::spawn_thread(time_limit, external.to_vec())
    }

    /// Returns the combined [`clock::CancelToken`] observed by downstream operations.
    #[must_use]
    pub fn token(&self) -> &clock::CancelToken {
        &self.token
    }

    /// Returns `true` if a background OS thread is backing this watchdog.
    #[must_use]
    pub fn has_thread(&self) -> bool {
        self.worker.is_some()
    }

    fn spawn_thread(
        time_limit: Option<Duration>,
        external: Vec<clock::CancelToken>,
    ) -> io::Result<TimeoutWatchdog> {
        let token = clock::CancelToken::new();
        let target = token.clone();
        let state = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_state = Arc::clone(&state);
        let deadline = time_limit.and_then(|limit| Instant::now().checked_add(limit));

        let handle = thread::Builder::new()
            .name(String::from("milp-watchdog"))
            .spawn(move || {
                let (lock, cvar) = &*worker_state;
                let mut stopped = lock_unpoisoned(lock);
                while !*stopped {
                    if external.iter().any(clock::CancelToken::is_cancelled) {
                        target.cancel();
                        break;
                    }
                    let wait = match deadline {
                        Some(end) => {
                            let now = Instant::now();
                            if now >= end {
                                target.cancel();
                                break;
                            }
                            let remaining = end.saturating_duration_since(now);
                            if external.is_empty() {
                                remaining
                            } else {
                                remaining.min(WATCHDOG_POLL_INTERVAL)
                            }
                        }
                        None => WATCHDOG_POLL_INTERVAL,
                    };
                    let (next, _) = match cvar.wait_timeout(stopped, wait) {
                        Ok(result) => result,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    stopped = next;
                }
            })?;

        Ok(TimeoutWatchdog {
            token,
            worker: Some(WatchdogWorker { state, handle }),
        })
    }
}

impl Drop for TimeoutWatchdog {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            let (lock, cvar) = &*worker.state;
            let mut stopped = lock_unpoisoned(lock);
            *stopped = true;
            cvar.notify_all();
            drop(stopped);
            if worker.handle.join().is_err() {
                tracing::error!("timeout watchdog thread panicked");
            }
        }
    }
}
