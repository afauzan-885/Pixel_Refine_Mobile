//! Bounded RAII buffer pooling, zero-copy `AHardwareBuffer` allocation, and
//! strip-tiling planner for `enhance_stack_core`.
//!
//! Keeps peak RAM predictable on 4 GB / 6 GB Android smartphones by reusing
//! 16 KB-aligned tensor buffers, shedding idle memory on pressure, and
//! allocating linear `AHardwareBuffer` (`DMA-BUF`) blobs directly via
//! `dlopen("libandroid.so")` when running on Android.

use core::ffi::c_void;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Default bucket alignment matching Android 15+ 16 KB memory page size.
pub const DEFAULT_BUCKET_ALIGN: usize = 16_384;

/// `AHARDWAREBUFFER_FORMAT_BLOB` for linear tensor storage.
pub const AHARDWAREBUFFER_FORMAT_BLOB: u32 = 0x21;
/// `AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN`.
pub const AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN: u64 = 3;
/// `AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN`.
pub const AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN: u64 = 3 << 4;
/// `AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER`.
pub const AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER: u64 = 1 << 24;

/// Idle-memory policy for [`ReusableBufferPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferPoolConfig {
    pub max_idle_bytes: usize,
    pub bucket_align: usize,
}

impl Default for BufferPoolConfig {
    fn default() -> Self {
        Self {
            max_idle_bytes: 128 * 1024 * 1024,
            bucket_align: DEFAULT_BUCKET_ALIGN,
        }
    }
}

impl BufferPoolConfig {
    /// Conservative 32 MB idle cap suitable for 4 GB RAM low-end phones.
    pub const fn low_memory() -> Self {
        Self {
            max_idle_bytes: 32 * 1024 * 1024,
            bucket_align: DEFAULT_BUCKET_ALIGN,
        }
    }

    pub fn bucket_size(self, requested: usize) -> usize {
        let align = if self.bucket_align.is_power_of_two() && self.bucket_align > 0 {
            self.bucket_align
        } else {
            DEFAULT_BUCKET_ALIGN
        };
        if requested == 0 {
            return align;
        }
        let mask = align - 1;
        requested.saturating_add(mask) & !mask
    }
}

/// Runtime telemetry snapshot for [`ReusableBufferPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolStats {
    pub hits: u64,
    pub misses: u64,
    pub returns: u64,
    pub evictions: u64,
    pub idle_bytes: usize,
    pub idle_count: usize,
}

struct PoolInner<T> {
    cfg: BufferPoolConfig,
    buckets: BTreeMap<usize, Vec<T>>,
    idle_bytes: usize,
    idle_count: usize,
    hits: u64,
    misses: u64,
    returns: u64,
    evictions: u64,
}

/// Thread-safe RAII buffer pool capped by [`BufferPoolConfig::max_idle_bytes`].
pub struct ReusableBufferPool<T> {
    inner: Arc<Mutex<PoolInner<T>>>,
}

impl<T> Clone for ReusableBufferPool<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> ReusableBufferPool<T> {
    pub fn new(cfg: BufferPoolConfig) -> Self {
        Self {
            inner: Arc::new(Mutex::new(PoolInner {
                cfg,
                buckets: BTreeMap::new(),
                idle_bytes: 0,
                idle_count: 0,
                hits: 0,
                misses: 0,
                returns: 0,
                evictions: 0,
            })),
        }
    }

    pub fn acquire<E, F>(&self, requested_bytes: usize, alloc: F) -> Result<PoolLease<T>, E>
    where
        F: FnOnce(usize) -> Result<T, E>,
    {
        let bucket = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let bucket = guard.cfg.bucket_size(requested_bytes);
            if let Some(list) = guard.buckets.get_mut(&bucket) {
                if let Some(item) = list.pop() {
                    guard.idle_bytes = guard.idle_bytes.saturating_sub(bucket);
                    guard.idle_count = guard.idle_count.saturating_sub(1);
                    guard.hits += 1;
                    return Ok(PoolLease {
                        pool: Arc::clone(&self.inner),
                        bucket_size: bucket,
                        item: Some(item),
                    });
                }
            }
            guard.misses += 1;
            bucket
        };

        let item = alloc(bucket)?;
        Ok(PoolLease {
            pool: Arc::clone(&self.inner),
            bucket_size: bucket,
            item: Some(item),
        })
    }

    /// Drops all idle pooled buffers immediately.
    pub fn trim(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let dropped = guard.idle_count as u64;
        guard.buckets.clear();
        guard.idle_bytes = 0;
        guard.idle_count = 0;
        guard.evictions += dropped;
    }

    pub fn stats(&self) -> PoolStats {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        PoolStats {
            hits: guard.hits,
            misses: guard.misses,
            returns: guard.returns,
            evictions: guard.evictions,
            idle_bytes: guard.idle_bytes,
            idle_count: guard.idle_count,
        }
    }
}

/// RAII handle that automatically returns a buffer to its pool on `Drop`.
pub struct PoolLease<T> {
    pool: Arc<Mutex<PoolInner<T>>>,
    bucket_size: usize,
    item: Option<T>,
}

impl<T> PoolLease<T> {
    pub fn bucket_size(&self) -> usize {
        self.bucket_size
    }

    pub fn get(&self) -> &T {
        self.item.as_ref().expect("lease live until drop")
    }

    pub fn get_mut(&mut self) -> &mut T {
        self.item.as_mut().expect("lease live until drop")
    }
}

impl<T> Drop for PoolLease<T> {
    fn drop(&mut self) {
        let Some(item) = self.item.take() else {
            return;
        };
        let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if guard.idle_bytes.saturating_add(self.bucket_size) > guard.cfg.max_idle_bytes {
            guard.evictions += 1;
            drop(item);
            return;
        }
        guard.buckets.entry(self.bucket_size).or_default().push(item);
        guard.idle_bytes += self.bucket_size;
        guard.idle_count += 1;
        guard.returns += 1;
    }
}

/// Horizontal processing strip with optional halo overlap for stencil/flow stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileStrip {
    pub read_start: usize,
    pub read_end: usize,
    pub write_start: usize,
    pub write_end: usize,
}

/// Plans non-overlapping output strips with `halo_rows` read overlap fitting strictly
/// within `max_scratch_bytes`.
pub fn compute_tile_plan(
    width: usize,
    height: usize,
    bytes_per_pixel: usize,
    halo_rows: usize,
    max_scratch_bytes: usize,
) -> Vec<TileStrip> {
    if height == 0 {
        return Vec::new();
    }
    let row_bytes = width.saturating_mul(bytes_per_pixel).max(1);
    let max_total_rows = (max_scratch_bytes / row_bytes).max(1);
    let core_rows = max_total_rows
        .saturating_sub(halo_rows.saturating_mul(2))
        .max(1);

    let mut strips = Vec::with_capacity((height + core_rows - 1) / core_rows);
    let mut y = 0usize;
    while y < height {
        let write_start = y;
        let write_end = (y + core_rows).min(height);
        let read_start = write_start.saturating_sub(halo_rows);
        let read_end = (write_end + halo_rows).min(height);
        strips.push(TileStrip {
            read_start,
            read_end,
            write_start,
            write_end,
        });
        y = write_end;
    }
    strips
}

/// Owned Android `AHardwareBuffer` (`DMA-BUF`) blob for zero-copy CPU/GPU sharing.
#[cfg(target_os = "android")]
pub struct AndroidAhbBlob {
    raw: *mut c_void,
    size_bytes: usize,
}

#[cfg(target_os = "android")]
unsafe impl Send for AndroidAhbBlob {}
#[cfg(target_os = "android")]
unsafe impl Sync for AndroidAhbBlob {}

#[cfg(target_os = "android")]
mod ahb_imp {
    use super::*;
    use core::ffi::{c_char, c_int};
    use std::sync::OnceLock;

    const RTLD_LOCAL: c_int = 0;
    #[cfg(target_pointer_width = "64")]
    const RTLD_NOW: c_int = 0x00002;
    #[cfg(not(target_pointer_width = "64"))]
    const RTLD_NOW: c_int = 0x00000;

    #[repr(C)]
    struct AHardwareBufferDesc {
        width: u32,
        height: u32,
        layers: u32,
        format: u32,
        usage: u64,
        stride: u32,
        rfu0: u32,
        rfu1: u64,
    }

    type AllocateFn =
        unsafe extern "C" fn(*const AHardwareBufferDesc, *mut *mut c_void) -> c_int;
    type ReleaseFn = unsafe extern "C" fn(*mut c_void);
    type LockFn =
        unsafe extern "C" fn(*mut c_void, u64, c_int, *const c_void, *mut *mut c_void) -> c_int;
    type UnlockFn = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    struct AhbSyms {
        _lib: usize,
        allocate: AllocateFn,
        release: ReleaseFn,
        lock: LockFn,
        unlock: UnlockFn,
    }
    unsafe impl Send for AhbSyms {}
    unsafe impl Sync for AhbSyms {}

    static SYMS: OnceLock<Option<AhbSyms>> = OnceLock::new();

    fn syms() -> Option<&'static AhbSyms> {
        SYMS.get_or_init(|| {
            let h = unsafe {
                dlopen(b"libandroid.so\0".as_ptr().cast::<c_char>(), RTLD_NOW | RTLD_LOCAL)
            };
            if h.is_null() {
                return None;
            }
            let get = |name: &'static [u8]| -> Option<*mut c_void> {
                let p = unsafe { dlsym(h, name.as_ptr().cast::<c_char>()) };
                if p.is_null() { None } else { Some(p) }
            };
            unsafe {
                Some(AhbSyms {
                    _lib: h as usize,
                    allocate: core::mem::transmute(get(b"AHardwareBuffer_allocate\0")?),
                    release: core::mem::transmute(get(b"AHardwareBuffer_release\0")?),
                    lock: core::mem::transmute(get(b"AHardwareBuffer_lock\0")?),
                    unlock: core::mem::transmute(get(b"AHardwareBuffer_unlock\0")?),
                })
            }
        })
        .as_ref()
    }

    impl AndroidAhbBlob {
        pub fn allocate(size_bytes: usize) -> Result<Self, String> {
            if size_bytes == 0 || size_bytes > u32::MAX as usize {
                return Err(format!("invalid AHardwareBuffer blob size: {size_bytes}"));
            }
            let s = syms().ok_or_else(|| "AHardwareBuffer unavailable in libandroid.so".to_string())?;
            let desc = AHardwareBufferDesc {
                width: size_bytes as u32,
                height: 1,
                layers: 1,
                format: AHARDWAREBUFFER_FORMAT_BLOB,
                usage: AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
                    | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN
                    | AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER,
                stride: size_bytes as u32,
                rfu0: 0,
                rfu1: 0,
            };
            let mut raw: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { (s.allocate)(&desc, &mut raw) };
            if rc != 0 || raw.is_null() {
                return Err(format!("AHardwareBuffer_allocate failed: {rc}"));
            }
            Ok(Self { raw, size_bytes })
        }

        pub fn raw(&self) -> *mut c_void {
            self.raw
        }

        pub fn size_bytes(&self) -> usize {
            self.size_bytes
        }

        pub fn lock_cpu(&self, usage: u64) -> Result<*mut u8, String> {
            let s = syms().ok_or_else(|| "AHardwareBuffer unavailable".to_string())?;
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { (s.lock)(self.raw, usage, -1, core::ptr::null(), &mut ptr) };
            if rc != 0 || ptr.is_null() {
                return Err(format!("AHardwareBuffer_lock failed: {rc}"));
            }
            Ok(ptr as *mut u8)
        }

        pub fn unlock_cpu(&self) -> Result<(), String> {
            let s = syms().ok_or_else(|| "AHardwareBuffer unavailable".to_string())?;
            let rc = unsafe { (s.unlock)(self.raw, core::ptr::null_mut()) };
            if rc != 0 {
                return Err(format!("AHardwareBuffer_unlock failed: {rc}"));
            }
            Ok(())
        }
    }

    impl Drop for AndroidAhbBlob {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                if let Some(s) = syms() {
                    unsafe { (s.release)(self.raw) };
                }
                self.raw = core::ptr::null_mut();
            }
        }
    }
}

/// Non-Android stub so `enhance_stack_core` builds cleanly on Windows dev hosts.
#[cfg(not(target_os = "android"))]
pub struct AndroidAhbBlob(());

#[cfg(not(target_os = "android"))]
impl AndroidAhbBlob {
    pub fn allocate(_size_bytes: usize) -> Result<Self, String> {
        Err("AHardwareBuffer is only available on Android".to_string())
    }

    pub fn raw(&self) -> *mut c_void {
        core::ptr::null_mut()
    }

    pub fn size_bytes(&self) -> usize {
        0
    }

    pub fn lock_cpu(&self, _usage: u64) -> Result<*mut u8, String> {
        Err("AHardwareBuffer is only available on Android".to_string())
    }

    pub fn unlock_cpu(&self) -> Result<(), String> {
        Err("AHardwareBuffer is only available on Android".to_string())
    }
}
