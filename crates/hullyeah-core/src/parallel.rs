//! Zero-dependency multi-core parallelism (`std::thread::scope` on native, sequential fallback on
//! `wasm32`) and fast non-cryptographic `FxHasher` for integer-keyed hot-loop tables.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(not(target_arch = "wasm32"))]
static INNER_DISABLED: AtomicBool = AtomicBool::new(false);

/// Disable nested inner parallelism while an outer batch pool already saturates all CPU cores.
#[inline]
pub fn set_inner_parallel_disabled(disabled: bool) {
    #[cfg(not(target_arch = "wasm32"))]
    INNER_DISABLED.store(disabled, Ordering::Relaxed);
    #[cfg(target_arch = "wasm32")]
    let _ = disabled;
}

/// Fast FxHash (multiply-xor-rotate) for integer / tuple keys in geometry hot paths.
/// Replaces SipHash-1-3 with 3x-5x faster lookups while keeping zero external dependencies.
#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517cc1b727220a95;

impl FxHasher {
    #[inline]
    fn add(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let v = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add(v);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let v = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add(v);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add(b as u64);
        }
    }
    #[inline]
    fn write_u8(&mut self, i: u8) { self.add(i as u64); }
    #[inline]
    fn write_u16(&mut self, i: u16) { self.add(i as u64); }
    #[inline]
    fn write_u32(&mut self, i: u32) { self.add(i as u64); }
    #[inline]
    fn write_u64(&mut self, i: u64) { self.add(i); }
    #[inline]
    fn write_usize(&mut self, i: usize) { self.add(i as u64); }
    #[inline]
    fn write_i32(&mut self, i: i32) { self.add(i as u64); }
    #[inline]
    fn write_i64(&mut self, i: i64) { self.add(i as u64); }
}

pub type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub type FxHashSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

#[inline]
pub fn fx_map<K, V>(cap: usize) -> FxHashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, BuildHasherDefault::default())
}

#[inline]
pub fn fx_set<K>(cap: usize) -> FxHashSet<K> {
    HashSet::with_capacity_and_hasher(cap, BuildHasherDefault::default())
}

/// Number of worker threads to use on native targets (`1` on `wasm32`).
#[inline]
pub fn worker_count() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if INNER_DISABLED.load(Ordering::Relaxed) {
            return 1;
        }
        use std::sync::OnceLock;
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 16))
                .unwrap_or(1)
        })
    }
}

/// Execute `f(start, end)` over contiguous non-overlapping chunks of `0..total` in parallel
/// (native) or sequentially (`wasm32` / small workloads), returning results in strict chunk order.
pub fn par_ranges<R, F>(total: usize, min_per_worker: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize, usize) -> R + Sync,
{
    if total == 0 {
        return Vec::new();
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = min_per_worker;
        return vec![f(0, total)];
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let max_w = worker_count();
        let workers = (total / min_per_worker.max(1)).clamp(1, max_w);
        if workers <= 1 {
            return vec![f(0, total)];
        }
        let step = total.div_ceil(workers);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            let f_ref = &f;
            for wi in 0..workers {
                let start = wi * step;
                if start >= total {
                    break;
                }
                let end = (start + step).min(total);
                handles.push(s.spawn(move || f_ref(start, end)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }
}

/// Execute `f(chunk_idx, start_elem, slice)` over disjoint mutable chunks of `buf` in parallel
/// (native) or sequentially (`wasm32`), guaranteeing lock-free zero-copy writes.
pub fn par_chunks_mut<T, R, F>(buf: &mut [T], chunk_unit: usize, min_units_per_worker: usize, f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(usize, usize, &mut [T]) -> R + Sync,
{
    let total_units = buf.len() / chunk_unit.max(1);
    if total_units == 0 {
        return Vec::new();
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = min_units_per_worker;
        return vec![f(0, total_units, buf)];
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let max_w = worker_count();
        let workers = (total_units / min_units_per_worker.max(1)).clamp(1, max_w);
        if workers <= 1 {
            return vec![f(0, total_units, buf)];
        }
        let units_per = total_units.div_ceil(workers);
        let elems_per = units_per * chunk_unit;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            let f_ref = &f;
            let mut unit_offset = 0usize;
            for chunk in buf.chunks_mut(elems_per) {
                let u0 = unit_offset;
                let u_cnt = chunk.len() / chunk_unit;
                unit_offset += u_cnt;
                handles.push(s.spawn(move || f_ref(u0, u0 + u_cnt, chunk)));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }
}
